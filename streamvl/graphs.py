"""CUDA graphs for the parts of a second of video whose kernels are the same every time.

Two parts qualify: the vision encoder, and the Gated DeltaNet layers, whose recurrent state has a fixed size. Full attention
doesn't, because its keys and values grow. Qwen3.5 has one full attention layer after every three Gated DeltaNet layers, so
each group of three is one graph. A graph also fixes the number of tokens, so there is one set of graphs per token count.

A graph reads and writes fixed addresses. All of them work on one shared buffer of recurrent states, and each stream's
states are copied into it before its graphs are replayed.
"""
import copy
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from transformers import DynamicCache, vision_utils

from .session import LanguageState, MemorySession


def capture(run, example):
    """Capture `run` as a CUDA graph. Returns its input buffer, the graph and the output it writes."""
    buffer, graph = example.clone(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(buffer)
    return buffer, graph, out


class VisionGraph:
    """The vision encoder for one frame pair of one size.

    Transformers computes positions, lengths and interpolation weights from the grid on every call, and reads some of them
    back from the GPU, which a graph can't contain. They only depend on the grid, so they are computed once here.
    """

    def __init__(self, engine, grid):
        self.engine, self.visual, self.patches, self.replays = engine, engine.model.model.visual, grid[0] * grid[1], 0
        v, merge = self.visual, self.visual.config.spatial_merge_size
        self.grid = torch.tensor([[1, *grid]], device=v.device)
        indices, weights = vision_utils.get_vision_interpolation_indices_and_weights(
            self.grid, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners, spatial_merge_size=merge)
        self.fixed = dict(interp_indices=indices, interp_weights=weights, max_seqlen=self.patches,
                          position_ids=vision_utils.get_vision_position_ids(self.grid, merge),
                          cu_seqlens=vision_utils.get_vision_cu_seqlens(self.grid))

    def capture(self, frames):
        pixels = self._pixels(frames)
        for _ in range(3):
            self._encode(pixels)
        self.graph = capture(self._encode, pixels)

    def _pixels(self, frames):
        pixels, _ = self.engine.preprocess_on_gpu(frames)
        if len(pixels) != self.patches:
            raise ValueError("a graph fits one size")
        return pixels

    def _encode(self, pixels):
        with self.engine.pairs_of_one_size():
            return self.visual(pixels, grid_thw=self.grid, return_dict=True, **self.fixed).pooler_output

    def __call__(self, frames):
        buffer, graph, out = self.graph
        buffer.copy_(self._pixels(frames))
        graph.replay()
        self.replays += 1
        return out.clone()  # the next replay overwrites it


class LanguageGraphs:
    """CUDA graphs of the Gated DeltaNet layers, for every stream of one model."""

    def __init__(self, core):
        self.core, self.groups = core, []  # consecutive Gated DeltaNet layers
        for i, kind in enumerate(core.config.layer_types):
            if kind == "linear_attention":
                if not self.groups or self.groups[-1][-1] != i - 1:
                    self.groups.append([])
                self.groups[-1].append(i)
        self.buffer = self.loaded = None      # the recurrent states every graph works on, and whose they are now
        self.graphs, self.replaying = {}, None  # {tokens: one graph per group}, and the set in use
        self.replays = Counter()              # by number of tokens
        self.fused = None                     # a FusedLayers, if it may run several streams in one pass
        for k, group in enumerate(self.groups):
            for i in group:
                layer = core.layers[i]
                layer.forward = self._replaced(k, i == group[0], layer.forward)

    def remove(self):
        for group in self.groups:
            for i in group:
                self.core.layers[i].__dict__.pop("forward", None)

    @contextmanager
    def paused(self):
        """Replay nothing inside this block, whatever the number of tokens."""
        graphs, self.graphs = self.graphs, {}
        try:
            yield
        finally:
            self.graphs = graphs

    def _replaced(self, k, first, usual):
        def forward(x, *args, **kwargs):
            if self.replaying is None:
                return usual(x, *args, **kwargs)
            if not first:
                return x  # the group's first layer already replayed the whole group
            buffer, graph, out = self.replaying[k]
            buffer.copy_(x)
            graph.replay()
            return out
        return forward

    def load(self, states):
        """Copy a stream's states into the shared buffer, and the ones in it back to their stream."""
        if states is not self.loaded:
            self.unload()
            self.buffer.copy_(states)
            self.loaded = states

    def unload(self):
        if self.loaded is not None:
            self.loaded.copy_(self.buffer)
        self.loaded = None

    def views(self, states):
        """{layer: its states} in a stream's own memory."""
        found = iter(states[a:b].view(dtype).view(shape) for a, b, dtype, shape in self.places)
        return {i: SimpleNamespace(conv_states=[next(found)], recurrent_states=[next(found)]) for g in self.groups for i in g}

    def adopt(self, cache):
        """Point a new stream's cache at the shared buffer. Returns the tensor that holds its states while another is loaded."""
        held = [states for g in self.groups for i in g
                for states in (cache.layers[i].conv_states, cache.layers[i].recurrent_states)]
        if self.buffer is None:
            self.places, end = [], 0
            for state in (states[0] for states in held):
                self.places.append((end, end + state.nbytes, state.dtype, state.shape))
                end += -(-state.nbytes // 256) * 256
            self.buffer = torch.empty(end, dtype=torch.uint8, device=held[0][0].device)
        else:
            self.unload()
        for states, (a, b, dtype, shape) in zip(held, self.places, strict=True):
            view = self.buffer[a:b].view(dtype).view(shape)
            view.copy_(states[0])
            states[0] = view
        self.loaded = torch.empty_like(self.buffer)
        return self.loaded

    def capture(self, cache, counts):
        """Capture every group for each of these token counts. `cache` is any adopted stream's."""
        shared = DynamicCache(config=self.core.config)  # the same buffer, without that stream's keys and values
        for group in self.groups:
            for i in group:
                shared.layers[i] = copy.copy(cache.layers[i])
        before, weight = self.buffer.clone(), self.core.layers[0].input_layernorm.weight
        for n in counts:
            x, graphs = torch.randn(1, n, weight.shape[0], dtype=weight.dtype, device=weight.device), []
            for group in self.groups:
                def run(x, group=group):
                    for i in group:
                        x = self.core.layers[i](x, position_embeddings=None, past_key_values=shared, use_cache=True)
                    return x
                for _ in range(3):  # flash-linear-attention's kernels tune themselves on the first calls with a new shape
                    run(x)
                graphs.append(capture(run, x))
            self.graphs[n] = graphs
        self.buffer.copy_(before)


class GraphState(LanguageState):
    """A LanguageState that replays a graph whenever there is one for the number of new tokens."""

    def __init__(self, engine, graphs):
        super().__init__(engine)
        self.graphs, self.states, self.own = graphs, None, None

    def extend(self, embeds, positions, advance):
        g, n = self.graphs, embeds.shape[1]
        if self.states is None:  # the first tokens of a stream create its states
            out = super().extend(embeds, positions, advance)
            self.states = g.adopt(self.cache)
            return out
        if g.fused and g.fused.waiting is not None:  # inside FusedLayers.one_pass
            g.unload()
            self.own = self.own or g.views(self.states)
            cache = SimpleNamespace(layers=[self.own.get(i, l) for i, l in enumerate(self.cache.layers)])
            g.fused.waiting.append((cache, embeds, positions + self.next_position))
            self.length += n
            self.next_position += advance
            return None
        g.load(self.states)
        g.replaying = g.graphs.get(n)
        try:
            return super().extend(embeds, positions, advance)
        finally:
            g.replays[n] += g.replaying is not None
            g.replaying = None

    def save(self, base=None):
        self.graphs.load(self.states)
        return super().save(base)

    def restore(self, saved):
        self.graphs.load(self.states)
        super().restore(saved)

    def tensors(self):
        self.graphs.load(self.states)
        return super().tensors()


class GraphSession(MemorySession):
    def __init__(self, engine, graphs, **kwargs):
        super().__init__(engine, **kwargs)
        self.state = GraphState(engine, graphs)
