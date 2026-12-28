"""Needs CUDA, the model weights and a clip. See test_engine.py."""
import pytest
import torch

from streamvl.video import load_window, stream_pairs
from tests.test_engine import CLIP, engine, logits_along, pytestmark  # noqa: F401


@pytest.fixture(scope="module")
def session(engine):  # noqa: F811
    from streamvl.session import VideoSession
    s = VideoSession(engine)
    for index, frames in stream_pairs(CLIP, end=58):
        s.add_pair(index, frames)
    return s


@pytest.mark.parametrize("start,end", [(28, 38), (31, 41), (0, 58)])
@torch.inference_mode()
def test_matches_uncached(engine, session, start, end):  # noqa: F811
    from streamvl.video import pair_range
    question = "Describe what happens."
    frames, indices, _ = load_window(CLIP, start, end)
    full = engine.preprocess(frames, indices, 2, question).to("cuda")
    wanted = pair_range(start, end, 2)
    cached = session.build_inputs(question, wanted)
    for key, value in cached.items():
        assert torch.equal(value, full[key]), key

    ids = engine.answer(CLIP, question, start, end, max_new_tokens=32).token_ids
    expected = logits_along(engine, full, ids)
    actual = logits_along(engine, cached, ids,
                          vision=torch.cat([session.pairs[p] for p in wanted]))
    p, q = expected.log_softmax(-1), actual.log_softmax(-1)
    assert (p.exp() * (p - q)).sum(-1).mean() < 0.005
    top2 = expected.topk(2).values
    flipped = expected.argmax(-1) != actual.argmax(-1)
    assert ((top2[:, 0] - top2[:, 1])[flipped] <= 0.25).all()


def test_refuses_pairs_it_has_not_seen(engine):  # noqa: F811
    from streamvl.session import VideoSession
    s = VideoSession(engine, max_pairs=3)
    for index, frames in stream_pairs(CLIP, end=5):
        s.add_pair(index, frames)
    assert list(s.pairs) == [2, 3, 4]
    with pytest.raises(KeyError):  # evicted
        s.ask("What is this?", 0, 4)
    with pytest.raises(KeyError):  # future
        s.ask("What is this?", 3, 6)
    with pytest.raises(ValueError, match="arrived after"):
        s.add_pair(4, frames)
