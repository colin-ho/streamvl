"""The model, and a baseline that recomputes the whole window for every question.

The stages are explicit so each can be timed and cached on its own.
"""
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch.nn.attention.bias import causal_lower_right
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5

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


# Full attention over a long history, at a cost close to the hardware's.
#
# Stock Transformers has two costs that grow with history. `DynamicLayer`
# concatenates, so every append rewrites all earlier keys and values. And when
# several tokens arrive on top of a cache it passes a mask, which rules out the
# Flash kernel, and expands the key/value heads into one real copy per query head
# sharing them (four for Qwen3.5-4B).
LONG_HISTORY = "sdpa_long_history"


def long_history_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Causal attention that describes the mask to Flash instead of building it."""
    new, total = query.shape[2], key.shape[2]
    if attention_mask is not None:
        raise ValueError("this attention is always causal and takes no mask")
    if new == 1 or new == total:  # Let SDPA select the backend.
        return sdpa_attention_forward(module, query, key, value, None, scaling=scaling, **kwargs)
    # Lower right: new token i sees all history and new tokens up to i. SDPA's own
    # is_causal means upper left, which would hide the history.
    out = scaled_dot_product_attention(
        query, key, value, attn_mask=causal_lower_right(new, total), scale=scaling,
        enable_gqa=key.shape[1] != query.shape[1])
    return out.transpose(1, 2).contiguous(), None


def no_mask(*args, attention_mask=None, **kwargs):
    if attention_mask is not None and not attention_mask.all():
        raise ValueError("padding is not supported")


ALL_ATTENTION_FUNCTIONS.register(LONG_HISTORY, long_history_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(LONG_HISTORY, no_mask)

# Transformers runs the vision encoder's attention once per frame pair, unless the attention's name has "flash" in it.
ONE_SIZE = "sdpa_flash_one_size"


def one_size_attention(module, query, key, value, attention_mask, scaling=None, cu_seq_lens_q=None, max_length_q=None, **kwargs):
    """Attention within each of many frame pairs of one size, in one call."""
    if (len(cu_seq_lens_q) - 1) * max_length_q != query.shape[2]:
        raise ValueError("every pair must have the same size")
    query, key, value = (t[0].unflatten(1, (-1, max_length_q)).transpose(0, 1) for t in (query, key, value))
    out = scaled_dot_product_attention(query, key, value, scale=scaling)
    return out.transpose(1, 2).flatten(0, 1)[None], None


ALL_ATTENTION_FUNCTIONS.register(ONE_SIZE, one_size_attention)


class GrowingLayer(DynamicLayer):
    """Keys and values in a buffer with spare room, so appends write only new tokens.

    The buffer doubles when full, so copying stays proportional to tokens added.
    """

    def __init__(self, max_length, initial=4096):
        super().__init__()
        self.max_length, self.capacity, self._initial = max_length, 0, initial

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if end > self.capacity:
            self._grow(end, key_states)
        self._keys[..., start:end, :] = key_states
        self._values[..., start:end, :] = value_states
        self.is_initialized = True
        self.truncate(end)
        return self.keys, self.values

    def truncate(self, length):
        """Keep the first `length` tokens. Nothing is copied or cleared."""
        self.keys, self.values = self._keys[..., :length, :], self._values[..., :length, :]

    def _grow(self, needed, like):
        if needed > self.max_length:
            raise RuntimeError(f"{needed} tokens exceeds the limit of {self.max_length}")
        start = self.get_seq_length()
        self.capacity = min(self.max_length, max(needed, 2 * self.capacity, self._initial))
        for name, old in (("_keys", self.keys), ("_values", self.values)):
            new = like.new_empty(*like.shape[:-2], self.capacity, like.shape[-1])
            if start:
                new[..., :start, :] = old
            setattr(self, name, new)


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

    @contextmanager
    def pairs_of_one_size(self):
        config = self.model.model.visual.config
        usual, config._attn_implementation = config._attn_implementation, ONE_SIZE
        try:
            yield
        finally:
            config._attn_implementation = usual

    def preprocess_on_gpu(self, frames):
        """Normalize frames and cut them into patches on the GPU. Returns the patches and the grid."""
        inputs = self.processor.video_processor(videos=[torch.from_numpy(frames).to("cuda")], do_sample_frames=False,
                                                do_resize=False, return_tensors="pt").to("cuda")
        return inputs["pixel_values_videos"].to(self.model.dtype), inputs["video_grid_thw"]

    def encode_pairs(self, frames, batch=32):
        """Visual embeddings of frames [2 * pairs, channels, height, width], as [pairs, tokens, size], and the grid of a pair."""
        out = []
        with self.pairs_of_one_size():
            for i in range(0, len(frames), 2 * batch):
                pixels, grid = self.preprocess_on_gpu(frames[i:i + 2 * batch])
                pairs, *size = grid[0].tolist()
                out.append(self.encode_vision(dict(pixel_values_videos=pixels, video_grid_thw=grid)).unflatten(0, (pairs, -1)))
        return torch.cat(out), tuple(size)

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
        self.logits = self.model.lm_head(hidden[:, -1])  # kept so multiple-choice letters can be compared
        return self.logits.argmax(-1)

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
