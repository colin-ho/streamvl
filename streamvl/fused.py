"""The language model with fused CUDA kernels (kernels.cu) for its Gated DeltaNet layers and norms.

`install` puts them in Transformers' layers, for one stream at a time. Calling a `FusedLayers` runs tokens of several
streams in one pass instead. The tokens are concatenated without padding, so projections, norms, MLPs and the fused kernels
launch once for all streams. Only full attention launches once per stream, because each has its own keys and values.

Transformers launches 68 kernels for each Gated DeltaNet layer and its MLP. With these it is 17.
"""
import ctypes
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

SOURCE = Path(__file__).with_name("kernels.cu")
NAMES = ["rmsnorm", "to_float8", "conv_norm", "recurrence", "norm_gate"]
COLUMNS = 4  # columns of a head's recurrent state per thread block
FLOAT8_MAX = 448


class Kernels:
    """kernels.cu, compiled at run time: for the GPU, or as C++ when the model is on the CPU."""

    def __init__(self, head, device):
        self.launches, self.gpu = 0, device.type == "cuda"
        options = [f"-DHEAD={head}", f"-DCOLUMNS={COLUMNS}", f"-DSCALE={head ** -.5:.10f}f"]
        if self.gpu:
            from torch.cuda._utils import _cuda_load_module, _nvrtc_compile
            binary, _ = _nvrtc_compile(SOURCE.read_text(), NAMES[0], nvcc_options=options)
            self.found = _cuda_load_module(binary, NAMES)
        else:
            built = Path(tempfile.mkdtemp()) / "kernels.so"
            subprocess.run(["clang++", "-std=c++17", "-O3", *options, "-x", "c++", "-shared", "-fPIC", str(SOURCE), "-o", str(built)],
                           check=True)
            self.found = ctypes.CDLL(str(built))

    def __call__(self, name, blocks, *args):
        self.launches += 1
        if self.gpu:
            self.found[name](grid=(blocks, 1, 1), block=(32, 1, 1), args=list(args))
        else:
            getattr(self.found, name)(blocks, *(ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a)
                                                for a in args))

    def to_float8(self, x, scale, out):
        """Divide x [1, heads, tokens, size] by its heads' scales and write it to `out` [1, tokens, heads, size] as FP8."""
        _, heads, tokens, size = x.shape
        if x.stride(-1) != 1 or not out.is_contiguous() or out.shape != (1, tokens, heads, size) or x.dtype != torch.bfloat16:
            raise ValueError("unsupported layout")
        self("to_float8", tokens * heads, x, scale, out, heads, heads // len(scale), x.stride(1), x.stride(2), size)


class FusedLayers:
    def __init__(self, core, attention):
        """`core` is the language model, `attention` the name of its attention function."""
        config, weight = core.config, core.layers[0].input_layernorm.weight
        self.core, self.kinds, self.attention = core, config.layer_types[:config.num_hidden_layers], attention
        self.kheads, self.vheads, self.head = config.linear_num_key_heads, config.linear_num_value_heads, config.linear_key_head_dim
        if config.linear_value_head_dim != self.head or self.head % 32 or weight.dtype != torch.bfloat16 or config.rms_norm_eps != 1e-6:
            raise ValueError("kernels.cu doesn't support this model")
        self.device, self.dtype, self.kernels = weight.device, weight.dtype, Kernels(self.head, weight.device)
        self.constants, self.norm_weights = {}, {}
        self.waiting = None  # inside `one_pass`, the tokens collected so far

    def on_gpu(self, values, dtype, reuse=True):
        """A list of numbers as a tensor. Reused ones are copied once, because a CUDA graph can't contain the copy."""
        key = dtype, tuple(values)
        if key in self.constants:
            return self.constants[key]
        there = torch.tensor(values, dtype=dtype)
        there = there.pin_memory().to(self.device, non_blocking=True) if self.kernels.gpu else there
        if reuse:
            self.constants[key] = there
        return there

    def layout(self, counts, reuse=True):
        """Each stream's first token, and each token's stream."""
        starts = [sum(counts[:n]) for n in range(len(counts) + 1)]
        both = self.on_gpu([*starts, *(n for n, count in enumerate(counts) for _ in range(count))], torch.int32, reuse)
        return both[:len(starts)], both[len(starts):]

    @staticmethod
    def addresses(caches):
        """Where one layer's convolution states are, for every stream, and then its recurrent states."""
        return [getattr(c, name)[0].data_ptr() for name in ("conv_states", "recurrent_states") for c in caches]

    def norm(self, module, x):
        """RMSNorm over the last dimension of x."""
        if x.ndim == 3 and not x.is_contiguous():
            raise ValueError("unsupported layout")
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        self.kernels("rmsnorm", x.numel() // x.shape[-1], x, module.weight, y, x.stride(-2), x.shape[-1])
        return y

    def gated_deltanet(self, m, x, caches, starts, stream, where=None):
        """One Gated DeltaNet layer. `caches` has its states for each stream, which are updated in place."""
        tokens, count, heads = x.shape[1], len(caches), 2 * self.kheads + self.vheads
        conv = caches[0].conv_states[0]
        if caches[0].recurrent_states[0].dtype != torch.float32 or conv.dtype != self.dtype:
            raise ValueError("kernels.cu doesn't support this state")
        where = self.on_gpu(self.addresses(caches), torch.int64) if where is None else where
        conv_at, state_at, held = where[:count], where[count:], conv.shape[-1]
        qkv, z, a, b = m.in_proj_qkv(x), m.in_proj_z(x), m.in_proj_a(x), m.in_proj_b(x)
        mixed, out, y = torch.empty_like(qkv), torch.empty_like(z), torch.empty_like(z)
        gate = torch.empty(tokens, self.vheads, 2, device=self.device)
        self.kernels("conv_norm", tokens * heads + tokens, qkv, m.conv1d.weight, conv_at, starts, stream, a, b, m.A_log, m.dt_bias,
                     mixed, gate, tokens, held, self.kheads, self.vheads)
        self.kernels("recurrence", count * self.vheads * self.head // COLUMNS, mixed, gate, state_at, starts, out, self.kheads, self.vheads)
        self.kernels("norm_gate", tokens * self.vheads + count * heads, out, z, m.norm.weight, qkv, conv_at, starts, y, tokens, held,
                     self.kheads, self.vheads)
        return m.out_proj(y)

    def full_attention(self, m, x, rotary, caches, bounds):
        """One full attention layer. Everything but the attention itself runs once for all streams."""
        shape = (1, x.shape[1], -1, m.head_dim)
        q, gate = m.q_proj(x).view(1, x.shape[1], -1, 2 * m.head_dim).chunk(2, -1)
        q = self.norm(m.q_norm, q).transpose(1, 2)
        k = self.norm(m.k_norm, m.k_proj(x).view(shape)).transpose(1, 2)
        v = m.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rotary)
        attend, outs = ALL_ATTENTION_FUNCTIONS[self.attention], []
        for cache, (i, j) in zip(caches, bounds, strict=True):
            keys, values = cache.update(k[:, :, i:j], v[:, :, i:j])
            outs.append(attend(m, q[:, :, i:j], keys, values, None, scaling=m.scaling)[0])
        out = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
        return m.o_proj(out.reshape(1, x.shape[1], -1) * torch.sigmoid(gate.reshape(1, x.shape[1], -1)))

    def __call__(self, caches, embeds, positions):
        """Append tokens to several streams in one pass. Each has a cache, embeddings [1, tokens, size] and positions [3, 1, tokens].

        Returns the last hidden states of all tokens, and where each stream's begin and end."""
        counts = [e.shape[1] for e in embeds]
        bounds = [(sum(counts[:n]), sum(counts[:n + 1])) for n in range(len(counts))]
        # The same streams seldom share a pass twice, so these aren't reused. One copy has the addresses for every layer
        starts, stream = self.layout(counts, reuse=False)
        recurrent = [i for i, kind in enumerate(self.kinds) if kind == "linear_attention"]
        every = self.on_gpu([a for i in recurrent for a in self.addresses([c.layers[i] for c in caches])], torch.int64, reuse=False)
        where = dict(zip(recurrent, every.split(2 * len(caches))))
        x = torch.cat(embeds, 1).to(self.dtype)
        rotary = self.core.rotary_emb(x, torch.cat([p[-3:] for p in positions], -1).to(x.device))
        for i, layer in enumerate(self.core.layers[:len(self.kinds)]):
            mine, h = [c.layers[i] for c in caches], self.norm(layer.input_layernorm, x)
            if i in where:
                x = x + self.gated_deltanet(layer.linear_attn, h, mine, starts, stream, where[i])
            else:
                x = x + self.full_attention(layer.self_attn, h, rotary, mine, bounds)
            x = x + layer.mlp(self.norm(layer.post_attention_layernorm, x))
        return self.norm(self.core.norm, x), bounds

    @contextmanager
    def one_pass(self):
        """Tokens that streams append inside this block all go through the model in one pass at its end."""
        self.waiting = []
        try:
            yield
            jobs = self.waiting
        finally:
            self.waiting = None
        if jobs:
            self(*map(list, zip(*jobs)))

    # -- one stream at a time, in Transformers' layers

    def _norms(self):
        for layer in self.core.layers:
            yield from (layer.input_layernorm, layer.post_attention_layernorm)
            if hasattr(layer, "self_attn"):
                yield from (layer.self_attn.q_norm, layer.self_attn.k_norm)

    def install(self, library=False):
        """Use these kernels in Transformers' layers, or with `library`, every fused kernel that flash-linear-attention has."""
        for m in self._norms():
            m.forward = self._library_norm(m) if library else (lambda x, m=m: self.norm(m, x))
        for i, kind in enumerate(self.kinds):
            if kind != "linear_attention":
                continue
            m = self.core.layers[i].linear_attn

            def forward(hidden_states, cache_params=None, attention_mask=None, m=m, i=i, usual=type(m).forward, **kwargs):
                x, cache = hidden_states, cache_params and cache_params.layers[i]
                if not cache or not cache.has_previous_state[0] or library and x.shape[1] == 1:
                    return usual(m, x, cache_params, attention_mask, **kwargs)
                if library:
                    return library_gated_deltanet(m, x, cache)
                return self.gated_deltanet(m, x, [cache], *self.layout([x.shape[1]]))
            m.forward = forward

    def uninstall(self):
        for m in (*self._norms(), *(l.linear_attn for l in self.core.layers if hasattr(l, "linear_attn"))):
            m.__dict__.pop("forward", None)

    def _library_norm(self, m):
        from fla.modules.norm.layernorm import rms_norm
        if m not in self.norm_weights:  # kept, because a CUDA graph holds its address
            self.norm_weights[m] = 1 + m.weight.float()
        return lambda x: rms_norm(x, self.norm_weights[m], None, eps=1e-6)


def library_gated_deltanet(m, x, cache):
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.modules.norm.fused_norm_gate import rms_norm_gated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    n, head = x.shape[1], (1, x.shape[1], -1, m.head_k_dim)
    mixed, conv = causal_conv1d(m.in_proj_qkv(x), m.conv1d.weight.squeeze(1), m.conv1d.bias, initial_state=cache.conv_states[0],
                                output_final_state=True, activation="silu")
    cache.conv_states[0].copy_(conv)
    q, k, v = (t.reshape(head) for t in mixed.split([m.key_dim, m.key_dim, m.value_dim], -1))
    out, state = chunk_gated_delta_rule(
        q, k, v, g=m.in_proj_a(x), beta=m.in_proj_b(x), A_log=m.A_log, dt_bias=m.dt_bias, initial_state=cache.recurrent_states[0],
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True)
    cache.update_recurrent_state(state)
    return m.out_proj(rms_norm_gated(out, m.in_proj_z(x).view(head), m.norm.weight, None, eps=1e-6).reshape(1, n, -1))
