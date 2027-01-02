"""The fused kernels and the KV caches. kernels.cu is compiled as C++ here, so this needs clang++ and no GPU or weights."""
import copy
import shutil
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from streamvl import kv_cache
from streamvl.engine import GrowingLayer
from streamvl.fused import FLOAT8_MAX, FusedLayers, Kernels
from streamvl.kv_cache import Float8Layer, VirtualLayer

pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
PAST, NEW = [20, 7, 15, 9], [13, 14, 1, 2]  # tokens of four streams
LIBRARY = ("causal_conv1d_update", "causal_conv1d_fn", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")


def causal(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """What long_history_attention computes, without CUDA."""
    new, total = query.shape[2], key.shape[2]
    key, value = (t.repeat_interleave(query.shape[1] // t.shape[1], 1) for t in (key, value))
    mask = torch.ones(new, total, dtype=torch.bool).tril(total - new)
    return scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("test_causal", causal)


@pytest.fixture(scope="module")
def model():
    """Three Gated DeltaNet layers and one of full attention, with random weights."""
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        initializer_range=.1)  # large enough for every layer to change the output
    config._attn_implementation = "test_causal"
    return qwen.Qwen3_5TextModel(config).to(torch.bfloat16).eval().requires_grad_(False)


def append(model, cache, x, start):
    """Transformers' own layers, in PyTorch whether or not flash-linear-attention is installed."""
    at = torch.arange(start, start + x.shape[1]).expand(3, 1, -1)
    with patch.multiple(qwen, **{name: getattr(getattr(qwen, name), "__wrapped__", getattr(qwen, name)) for name in LIBRARY}):
        return model(inputs_embeds=x, position_ids=at, past_key_values=cache, use_cache=True).last_hidden_state


def states(cache):
    return torch.cat([t.float().flatten() for l in cache.layers for t in (
        (l.recurrent_states[0], l.conv_states[0]) if hasattr(l, "recurrent_states") else (l.keys, l.values))])


@torch.inference_mode()
def test_one_pass_matches_transformers(model):
    """Against the same layers in 32 bits, the fused kernels round no worse than Transformers' 16 bits. And a stream gets
    the same bits whether or not others share its pass."""
    exact, fused = copy.deepcopy(model).float(), FusedLayers(model, "test_causal")
    video = [torch.randn(1, a + b, 128) for a, b in zip(PAST, NEW)]
    error = lambda got, want: ((got.float() - want).norm() / want.norm()).item()

    def start(m, dtype):
        caches = [DynamicCache(config=m.config) for _ in video]
        for cache, x, n in zip(caches, video, PAST):
            append(m, cache, x[:, :n].to(dtype), 0)
        return caches
    truth, usual = start(exact, torch.float32), start(model, torch.bfloat16)
    shared, alone = start(model, torch.bfloat16), start(model, torch.bfloat16)
    new = [x[:, n:].bfloat16() for x, n in zip(video, PAST)]
    at = [torch.arange(a, a + b).expand(3, 1, -1) for a, b in zip(PAST, NEW)]
    hidden, bounds = fused(shared, new, at)
    for n, (i, j) in enumerate(bounds):
        want = append(exact, truth[n], new[n].float(), PAST[n])
        stock = append(model, usual[n], new[n], PAST[n])
        assert error(hidden[:, i:j], want) < 1.5 * error(stock, want) < .1
        assert error(states(shared[n]), states(truth[n])) < 1.5 * error(states(usual[n]), states(truth[n])) < .1
        by_itself, _ = fused([alone[n]], [new[n]], [at[n]])
        assert torch.equal(by_itself, hidden[:, i:j]) and torch.equal(states(alone[n]), states(shared[n]))


@torch.inference_mode()
def test_installed_kernels_match_one_pass(model):
    fused, x = FusedLayers(model, "test_causal"), torch.randn(1, 30, 128).bfloat16()
    installed, called = DynamicCache(config=model.config), DynamicCache(config=model.config)
    for cache in (installed, called):
        append(model, cache, x[:, :20], 0)
    hidden, _ = fused([called], [x[:, 20:]], [torch.arange(20, 30).expand(3, 1, -1)])
    fused.install()
    before = fused.kernels.launches
    try:
        out = append(model, installed, x[:, 20:], 20)
    finally:
        fused.uninstall()
    assert fused.kernels.launches > before
    assert torch.equal(out, hidden) and torch.equal(states(installed), states(called))
    before = fused.kernels.launches
    append(model, installed, x[:, :1], 30)
    assert fused.kernels.launches == before


def test_float8_matches_pytorch():
    """Every finite 16-bit number, then heads that share a scale."""
    kernels = Kernels(32, torch.device("cpu"))

    def check(x, scale):
        _, heads, tokens, size = x.shape
        out = torch.empty(1, tokens, heads, size, dtype=torch.uint8)
        kernels.to_float8(x, scale, out)
        wide = x / scale.repeat_interleave(heads // len(scale))[:, None, None]
        want = wide.clamp(-FLOAT8_MAX, FLOAT8_MAX).to(torch.float8_e4m3fn).transpose(1, 2).contiguous()
        assert torch.equal(out, want.view(torch.uint8))
    every = torch.arange(2**16, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    every = every[every.isfinite()].view(1, 1, -1, 256)
    for scale in (1., .37, 3e-3, 211.7):
        check(every, torch.tensor([scale]))
    check(torch.randn(1, 5, 8, 32).bfloat16().transpose(1, 2), torch.tensor([.01, .02]))


class Memory:
    """VirtualMemory in ordinary memory. What isn't mapped holds other values."""
    page = 4096

    def __init__(self, size):
        self.mapped, self.all = 0, torch.full((-(-size // self.page) * self.page // 2,), 77, dtype=torch.int16)

    def grow(self, size):
        self.mapped = max(self.mapped, -(-size // self.page) * self.page)

    def shrink(self, size):
        self.mapped = min(self.mapped, -(-size // self.page) * self.page)
        self.all[self.mapped // 2:] = 77

    def tensor(self):
        return self.all


@pytest.fixture
def ordinary_memory(monkeypatch):
    monkeypatch.setattr(kv_cache, "VirtualMemory", Memory)


def test_virtual_layer_matches_growing_layer(ordinary_memory):
    usual, ours = GrowingLayer(max_length=300), VirtualLayer(max_length=300)
    for n in (20, 1, 90, 1):
        new = torch.randn(2, 1, 2, n, 32).bfloat16()
        for a, b in zip(usual.update(*new), ours.update(*new), strict=True):
            assert torch.equal(a, b)
    assert ours.get_seq_length() == 112 <= ours.capacity < 300
    for layer in (usual, ours):
        layer.truncate(50)
    ours.shrink(50)
    new = torch.randn(2, 1, 2, 100, 32).bfloat16()
    for a, b in zip(usual.update(*new), ours.update(*new), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError, match="exceeds"):
        ours.update(*torch.randn(2, 1, 2, 151, 32).bfloat16())


def test_float8_layer_keeps_its_first_scales(ordinary_memory):
    layer = Float8Layer(max_length=300)
    layer.kernels = Kernels(32, torch.device("cpu"))
    first, second = torch.randn(2, 2, 1, 2, 40, 32).bfloat16()
    layer.update(*first)
    scales = [s.clone() for s in layer.scales]
    stored = layer.update(*(second * 1.5))
    for got, a, b, scale, same in zip(stored, first, second * 1.5, layer.scales, scales):
        assert torch.equal(scale, same)
        assert torch.allclose(scale * FLOAT8_MAX, 2 * a.float().abs().amax((0, 2, 3)))  # room for values twice as large
        want = (torch.cat([a, b], 2).float() / scale[:, None, None]).clamp(-FLOAT8_MAX, FLOAT8_MAX)
        assert torch.equal(got.contiguous().view(torch.float8_e4m3fn).float(), want.to(torch.float8_e4m3fn).float())
