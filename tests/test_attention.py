from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.cache_utils import DynamicLayer

from streamvl.attention import GrowingLayer, long_history_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("history", [0, 7, 3000])
def test_sees_all_history_and_no_future(history):
    """Each query points hard at the *last* key, so any causality slip is obvious."""
    torch.manual_seed(0)
    new, total, dim = 5, history + 5, 128
    module = SimpleNamespace(num_key_value_groups=4, is_causal=True, training=False)
    key, value = torch.randn(2, 1, 4, total, dim, device="cuda", dtype=torch.bfloat16)
    query = (key[:, :, -1:].repeat_interleave(4, 1).expand(-1, -1, new, -1)
             + torch.randn(1, 16, new, dim, device="cuda", dtype=torch.bfloat16))

    def reference(diagonal):
        mask = torch.ones(new, total, dtype=torch.bool, device="cuda").tril(diagonal)
        k, v = (t.float().repeat_interleave(4, 1) for t in (key, value))
        return scaled_dot_product_attention(query.float(), k, v, attn_mask=mask).transpose(1, 2)

    def error(diagonal):
        expected = reference(diagonal)
        return ((actual.float() - expected).norm() / expected.norm()).item()

    actual, _ = long_history_attention(module, query, key, value, None)
    assert error(history) < 0.02
    assert error(history + 1) > 0.1  # one token of future
    assert history == 0 or error(0) > 0.1  # SDPA's is_causal: history hidden


def test_growing_layer_matches_concatenation():
    torch.manual_seed(0)
    stock, ours = DynamicLayer(), GrowingLayer(max_length=40, initial=4)
    for n in (3, 1, 9, 1, 20):
        k, v = torch.randn(2, 1, 4, n, 8)
        for a, b in zip(stock.update(k, v), ours.update(k, v), strict=True):
            assert torch.equal(a, b)
    assert ours.get_seq_length() == 34 and ours.capacity == 40
    kept = ours.keys[..., :13, :].clone()
    ours.truncate(13)
    ours.update(*torch.randn(2, 1, 4, 2, 8))
    assert ours.get_seq_length() == 15 and torch.equal(ours.keys[..., :13, :], kept)
    with pytest.raises(RuntimeError, match="exceeds"):
        ours.update(*torch.randn(2, 1, 4, 26, 8))
