"""Baseline engine: recompute the whole window for every question.

The stages are explicit so each can be timed, and later cached, on its own.
"""
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5

from .attention import LONG_HISTORY
from .video import load_window

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


# Transformers swaps in fla's Triton kernels when flash-linear-attention is
# installed. Keep both versions so either can be selected and compared.
_FAST = {name: getattr(modeling_qwen3_5, name)
         for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")}
KERNELS = {"fla": _FAST, "reference": {k: f.__wrapped__ for k, f in _FAST.items()}}


def use_linear_attention(name):
    """Select the linear-attention kernels for every engine in this process."""
    for attr, fn in KERNELS[name].items():
        setattr(modeling_qwen3_5, attr, fn)


@dataclass
class Result:
    text: str
    token_ids: list
    ttft_ms: float
    stages_ms: dict
    step_ms: list = field(repr=False)
    counts: dict


@dataclass
class Generation:
    text: str
    token_ids: list
    first_token_at: float  # host clock
    prefill_ms: float
    step_ms: list


class Engine:
    def __init__(self, attn="sdpa", linear_attention="fla"):
        use_linear_attention(linear_attention)
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16,
            attn_implementation=attn, device_map="cuda").eval().requires_grad_(False)
        if attn == "sdpa":
            self.model.model.language_model.config._attn_implementation = LONG_HISTORY
        tokenizer = self.processor.tokenizer
        self.stop_ids = {tokenizer.convert_tokens_to_ids(t)
                         for t in ("<|im_end|>", "<|endoftext|>")}

    def prompt(self, question):
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": question}]}]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def preprocess(self, frames, indices, fps, question):
        # Indices count from t=0 of the video, so prompt timestamps are absolute.
        metadata = {"fps": fps, "frames_indices": list(indices),
                    "total_num_frames": indices[-1] + 1}
        return self.processor(
            text=[self.prompt(question)], videos=[torch.from_numpy(frames)], video_metadata=[metadata],
            do_sample_frames=False, do_resize=False, return_tensors="pt")

    def encode_vision(self, inputs):
        out = self.model.model.get_video_features(
            inputs["pixel_values_videos"].to(self.model.dtype), inputs["video_grid_thw"],
            return_dict=True)
        return torch.cat(out.pooler_output)

    def prefill(self, inputs, vision):
        """Run the prompt through the language model; return cache and next token."""
        core = self.model.model
        ids = inputs["input_ids"]
        embeds = core.get_input_embeddings()(ids)
        mask = (ids == self.model.config.video_token_id).unsqueeze(-1)
        embeds = embeds.masked_scatter(mask, vision.to(embeds.dtype))
        positions, core.rope_deltas = core.get_rope_index(
            ids, video_grid_thw=inputs["video_grid_thw"],
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"])
        out = core.language_model(inputs_embeds=embeds, position_ids=positions, use_cache=True)
        return out.past_key_values, self._pick(out.last_hidden_state)

    def step(self, token, cache):
        out = self.model.model(input_ids=token.view(1, 1), past_key_values=cache, use_cache=True)
        return self._pick(out.last_hidden_state)

    def _pick(self, hidden):
        return self.model.lm_head(hidden[:, -1]).argmax(-1)

    def generate(self, inputs, vision, max_new_tokens):
        """Prefill a whole prompt, then decode."""
        cache = None

        def prefill():
            nonlocal cache
            cache, token = self.prefill(inputs, vision)
            return token
        return self.decode(prefill, lambda token: self.step(token, cache), max_new_tokens)

    @torch.inference_mode()
    def decode(self, prefill, step, max_new_tokens):
        """Time `prefill`, then pick the most likely token until a stop token."""
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        token = prefill()
        end.record()
        ids = [token.item()]  # .item() waits for the GPU
        first = previous = time.perf_counter()
        step_ms = []
        while ids[-1] not in self.stop_ids and len(ids) < max_new_tokens:
            token = step(token)
            ids.append(token.item())
            now = time.perf_counter()
            step_ms.append((now - previous) * 1e3)
            previous = now
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        return Generation(text, ids, first, start.elapsed_time(end), step_ms)

    @torch.inference_mode()
    def answer(self, path, question, start, end, fps=2, max_new_tokens=64):
        """Answer a question arriving at `end`, seeing only [start, end)."""
        host = [time.perf_counter()]
        frames, indices, decoded = load_window(path, start, end, fps)
        host.append(time.perf_counter())
        inputs = self.preprocess(frames, indices, fps, question)
        host.append(time.perf_counter())
        inputs = inputs.to("cuda")
        torch.cuda.synchronize()
        host.append(time.perf_counter())
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before.record()
        vision = self.encode_vision(inputs)
        after.record()
        gen = self.generate(inputs, vision, max_new_tokens)

        return Result(
            text=gen.text, token_ids=gen.token_ids,
            ttft_ms=(gen.first_token_at - host[0]) * 1e3,
            stages_ms={"decode_video": (host[1] - host[0]) * 1e3,
                       "preprocess": (host[2] - host[1]) * 1e3,
                       "transfer": (host[3] - host[2]) * 1e3,
                       "vision": before.elapsed_time(after),
                       "prefill": gen.prefill_ms},
            step_ms=gen.step_ms,
            counts={"frames": len(frames), "frames_decoded": decoded,
                    "vision_tokens": len(vision),
                    "prompt_tokens": inputs["input_ids"].shape[1],
                    "new_tokens": len(gen.token_ids)})
