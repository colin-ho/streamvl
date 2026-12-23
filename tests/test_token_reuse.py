"""The reuse policies on small CPU tensors. No model needed."""
import torch

from scripts.token_reuse import (always, by_chance, by_cosine, errors, every_other, rebuild, sent_bytes,
                                 stale_runs, token_ages)


def stream(groups=12, positions=20, width=16, drift=.3):
    torch.manual_seed(0)
    steps = torch.randn(groups, positions, width) * drift
    steps[0] /= drift
    return steps.cumsum(0).bfloat16()


def test_off_is_the_input():
    x = stream()
    out, masks = rebuild(x, by_cosine(float("inf")))
    assert torch.equal(out, x) and not masks.any()


def test_compares_with_delivered_tokens_not_the_previous_input():
    # Turn 20 degrees per step: neighbours stay similar, but drift adds up.
    angle = torch.arange(6) * torch.pi / 9
    x = torch.stack([angle.cos(), angle.sin()], -1)[:, None]
    _, masks = rebuild(x, by_cosine(.70))  # allows up to 45 degrees
    assert masks[:, 0].tolist() == [False, True, True, False, True, True]


def test_reused_tokens_are_exact_copies_and_error_is_bounded():
    x = stream()
    out, masks = rebuild(x, by_cosine(.9))
    assert masks.any() and not masks[1:].all()
    for t in range(1, len(x)):
        assert torch.equal(out[t][masks[t]], out[t-1][masks[t]])
        assert torch.equal(out[t][~masks[t]], x[t][~masks[t]])
    assert (errors(out, x)[1] > .9).all()


def test_causal():
    x = stream()
    changed = x.clone()
    changed[7:] = 5
    for choose in (lambda: by_cosine(.9), lambda: by_chance([5] * 12, "k"), lambda: always):
        assert torch.equal(rebuild(x, choose())[0][:7], rebuild(changed, choose())[0][:7])


def test_random_matches_counts_and_repeats():
    x = stream()
    counts = rebuild(x, by_cosine(.9))[1].sum(1).tolist()
    a, b, c = (rebuild(x, by_chance(counts, s, "v", .9))[1] for s in (0, 0, 1))
    assert a.sum(1).tolist() == counts and torch.equal(a, b) and not torch.equal(a, c)


def test_first_group_only():
    x = stream()
    out, masks = rebuild(x, always)
    assert (out == x[0]).all() and token_ages(masks)[-1].unique().tolist() == [11]


def test_ages_runs_and_bytes():
    masks = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]]).bool()
    ages = token_ages(masks)
    assert ages.tolist() == [[0, 0], [1, 0], [2, 1], [0, 2]]
    assert stale_runs(ages) == ({2: 1}, {2: 1})
    assert sent_bytes(masks, 10).tolist() == [40, 21, 1, 21]


def test_every_other_group():
    x = stream(groups=5)
    out, masks = rebuild(x, every_other)
    assert masks.all(1).tolist() == [False, True, False, True, False]
    assert torch.equal(out, x[[0, 0, 2, 2, 4]])
