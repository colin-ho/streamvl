"""Language-model state that grows with the video and survives questions.

The prompt puts the video before the question, so everything computed for the
video is valid for any question. Each frame pair is prefilled once, on arrival.
A question continues from that state, then the state is rolled back.

Rollback differs by layer type. Full attention appends one entry per token, so
dropping the newest entries is enough. Linear attention folds every token into one
fixed-size state in place, which cannot be undone, so it has to be copied first.
"""
import time

import torch
from transformers import DynamicCache

from .attention import GrowingLayer
from .engine import Result
from .session import VISION_TOKEN_TYPE, VideoSession


class LanguageState:
    """A resumable prefix: the layer caches plus where the next token goes."""

    def __init__(self, engine):
        self.core = engine.model.model
        config = self.core.language_model.config
        self.cache = DynamicCache(config=config)
        for i, kind in enumerate(config.layer_types):
            if kind == "full_attention":
                self.cache.layers[i] = GrowingLayer(config.max_position_embeddings)
        self.length = 0         # tokens seen
        self.next_position = 0  # M-RoPE position; lags length, as a frame spans few positions

    def extend(self, embeds, positions, advance):
        """Append tokens. `positions` are relative to the end of the prefix."""
        out = self.core.language_model(
            inputs_embeds=embeds, position_ids=positions + self.next_position,
            past_key_values=self.cache, use_cache=True)
        self.length += embeds.shape[1]
        self.next_position += advance
        return out.last_hidden_state

    def _split_layers(self):
        linear = [l for l in self.cache.layers if hasattr(l, "recurrent_states")]
        return linear, [l for l in self.cache.layers if not hasattr(l, "recurrent_states")]

    def save(self):
        return (self.length, self.next_position,
                [(l.recurrent_states[0].clone(), l.conv_states[0].clone())
                 for l in self._split_layers()[0]])

    def restore(self, saved):
        linear, full = self._split_layers()
        self.length, self.next_position, linear_saved = saved
        for layer, (recurrent, conv) in zip(linear, linear_saved, strict=True):
            layer.recurrent_states[0].copy_(recurrent)
            layer.conv_states[0].copy_(conv)
        for layer in full:
            layer.truncate(self.length)

    def tensors(self):
        linear, full = self._split_layers()
        return ([t for l in linear for t in (l.recurrent_states[0], l.conv_states[0])],
                [t for l in full for t in (l.keys, l.values)])


class MemorySession(VideoSession):
    """A stream whose questions see everything since `memory_start`.

    `ask` still answers about any cached window by prefilling it. `ask_memory`
    is the fast path, but its window cannot be chosen per question: old frames
    cannot be removed from linear-attention state. `restart` begins a new one.
    """

    def __init__(self, engine, fps=2, max_pairs=600):
        super().__init__(engine, fps, max_pairs)
        self.max_tokens = engine.model.config.text_config.max_position_embeddings
        self.state, self.memory_start = LanguageState(engine), None

    @torch.inference_mode()
    def add_pair(self, index, frames):
        timings = super().add_pair(index, frames)
        t0 = time.perf_counter()
        self._remember([index])
        torch.cuda.synchronize()
        return {**timings, "language": (time.perf_counter() - t0) * 1e3}

    @torch.inference_mode()
    def restart(self, start):
        """Forget everything before `start` seconds, using cached embeddings."""
        kept = [p for p in self.pairs if p >= start * self.fps / 2]
        if not kept:
            raise KeyError(f"no cached pairs at or after {start} s")
        self.state = LanguageState(self.engine)
        self._remember(kept)

    def _remember(self, wanted):
        text = "".join(self.pair_text(p) for p in wanted)
        if self.state.length == 0:
            text, self.memory_start = self._head + text, wanted[0]
        ids = torch.tensor([self._encode_text(text)])
        if self.state.length + ids.shape[1] > self.max_tokens:
            raise RuntimeError("language memory is full; call restart()")
        core = self.engine.model.model
        is_video = ids == self.engine.model.config.video_token_id
        # Positions depend only on the layout, so work them out on the CPU.
        positions, delta = core.get_rope_index(
            ids, video_grid_thw=torch.tensor([[len(wanted), *self.grid]]),
            mm_token_type_ids=is_video.int() * VISION_TOKEN_TYPE)
        embeds = core.get_input_embeddings()(ids.to("cuda"))
        embeds[is_video.to("cuda")] = torch.cat([self.pairs[p] for p in wanted]).to(embeds.dtype)
        self.state.extend(embeds, positions.to("cuda"), ids.shape[1] + delta.item())

    def extend_text(self, ids):
        """Continue the state with plain text tokens; return hidden states."""
        core = self.engine.model.model
        positions = torch.arange(ids.shape[1], device="cuda").expand(3, 1, -1)
        return self.state.extend(core.get_input_embeddings()(ids), positions, ids.shape[1])

    def question_ids(self, question):
        ids = self._encode_text(self._middle + question + self._tail)
        if self.engine.model.config.video_token_id in ids:
            raise ValueError("question must not contain video placeholder tokens")
        return torch.tensor([ids], device="cuda")

    @torch.inference_mode()
    def ask_memory(self, question, max_new_tokens=64):
        """Answer from everything remembered, leaving the memory unchanged."""
        if self.state.length == 0:
            raise KeyError("no video remembered yet")
        t0 = time.perf_counter()
        ids = self.question_ids(question)
        if self.state.length + ids.shape[1] + max_new_tokens > self.max_tokens:
            raise RuntimeError("language memory is full; call restart()")
        history, pick = self.state.length, self.engine._pick
        saved = self.state.save()
        t1 = time.perf_counter()
        try:
            gen = self.engine.decode(
                lambda: pick(self.extend_text(ids)),
                lambda token: pick(self.extend_text(token.view(1, 1))), max_new_tokens)
        finally:
            self.state.restore(saved)
        return Result(
            text=gen.text, token_ids=gen.token_ids, ttft_ms=(gen.first_token_at - t0) * 1e3,
            stages_ms={"tokenize_and_save": (t1 - t0) * 1e3, "prefill": gen.prefill_ms},
            step_ms=gen.step_ms,
            counts={"history_tokens": history, "prompt_tokens": ids.shape[1],
                    "new_tokens": len(gen.token_ids)})
