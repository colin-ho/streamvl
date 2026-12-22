"""One video stream with cached vision embeddings.

Vision work happens once, as each frame pair arrives. A question looks up the
pairs in its window and only runs the language model.

This is sound because vision attention never crosses a pair, and time reaches
the model as prompt text, not through the embeddings. A cached pair is only
valid for one video, sampling rate and resolution, so a session fixes all three.
"""
import time
from collections import OrderedDict

import torch

from .engine import Result
from .video import PAIR, pair_range

VISION_TOKEN_TYPE = 2  # marks video tokens in mm_token_type_ids


class VideoSession:
    def __init__(self, engine, fps=2, max_pairs=600):
        self.engine, self.fps, self.max_pairs = engine, fps, max_pairs
        self.pairs = OrderedDict()  # pair index -> (tokens, hidden) on the GPU
        self.grid = None  # patches per pair as (height, width)
        self.newest = -1
        tokenizer = engine.processor.tokenizer
        # The processor would replace this placeholder; split around it instead.
        prompt = engine.prompt("\0")
        head, rest = prompt.split("<|video_pad|>")
        self._head, (self._middle, self._tail) = head, rest.split("\0")
        self._encode_text = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def add_pair(self, index, frames):
        """Encode and store one frame pair. Returns stage timings in ms."""
        if index <= self.newest:
            raise ValueError(f"pair {index} arrived after pair {self.newest}")
        embedding, timings = self._encode_pair(frames)
        self.newest = index
        self.pairs[index] = embedding
        while len(self.pairs) > self.max_pairs:
            self.pairs.popitem(last=False)
        return timings

    def _encode_pair(self, frames):
        t0 = time.perf_counter()
        inputs = self.engine.processor.video_processor(
            videos=[torch.from_numpy(frames)], do_sample_frames=False, do_resize=False,
            return_tensors="pt")
        t, height, width = inputs["video_grid_thw"][0].tolist()
        if t != 1 or self.grid not in (None, (height, width)):
            raise ValueError("every pair in a session must be 2 frames at one resolution")
        t1 = time.perf_counter()
        inputs = inputs.to("cuda")
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        embedding = self.engine.encode_vision(inputs)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        self.grid = (height, width)
        return embedding, {"preprocess": (t1 - t0) * 1e3, "transfer": (t2 - t1) * 1e3,
                           "vision": (t3 - t2) * 1e3}

    @property
    def cache_bytes(self):
        return sum(p.nbytes for p in self.pairs.values())

    def stamp(self, pair):
        """A pair's timestamp as the prompt writes it: the mean time of its two frames."""
        return f"<{(pair * PAIR + (pair * PAIR + PAIR - 1)) / 2 / self.fps:.1f} seconds>"

    def pair_text(self, stamp):
        """Prompt text for one pair: its timestamp, then a slot per visual token."""
        merge = self.engine.model.config.vision_config.spatial_merge_size
        return (f"{stamp}<|vision_start|>"
                + "<|video_pad|>" * (self.grid[0] * self.grid[1] // merge**2) + "<|vision_end|>")

    def build_inputs(self, question, wanted):
        """The prompt the processor would build, without needing any pixels."""
        text = self._head + "".join(self.pair_text(self.stamp(p)) for p in wanted)
        ids = torch.tensor([self._encode_text(text + self._middle + question + self._tail)])
        is_video = ids == self.engine.model.config.video_token_id
        if is_video.sum() != sum(len(self.pairs[p]) for p in wanted):
            raise ValueError("question must not contain video placeholder tokens")
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                  "mm_token_type_ids": is_video.int() * VISION_TOKEN_TYPE,
                  "video_grid_thw": torch.tensor([[len(wanted), *self.grid]])}
        return {k: v.to("cuda") for k, v in inputs.items()}

    @torch.inference_mode()
    def ask(self, question, start, end, max_new_tokens=64):
        """Answer about [start, end) using only pairs already in the cache."""
        t0 = time.perf_counter()
        wanted = pair_range(start, end, self.fps)
        missing = [p for p in wanted if p not in self.pairs]
        if missing:
            raise KeyError(f"pairs not cached (not yet seen, or evicted): {missing}")
        inputs = self.build_inputs(question, wanted)
        t1 = time.perf_counter()
        vision = torch.cat([self.pairs[p] for p in wanted])
        gen = self.engine.generate(inputs, vision, max_new_tokens)
        return Result(
            text=gen.text, token_ids=gen.token_ids, ttft_ms=(gen.first_token_at - t0) * 1e3,
            stages_ms={"build_prompt": (t1 - t0) * 1e3, "prefill": gen.prefill_ms},
            step_ms=gen.step_ms,
            counts={"vision_tokens": len(vision), "prompt_tokens": inputs["input_ids"].shape[1],
                    "new_tokens": len(gen.token_ids)})
