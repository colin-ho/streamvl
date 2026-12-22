"""Needs CUDA, the model weights and data/kitchen.mp4."""
import pytest
import torch

from streamvl.video import pair_range, stream_pairs
from tests.test_engine import CLIP, engine, logits_along, pytestmark  # noqa: F401

QUESTION = "Describe what happens."


def fill(engine, end, **kwargs):  # noqa: F811
    from streamvl.memory import MemorySession
    s = MemorySession(engine, **kwargs)
    for index, frames in stream_pairs(CLIP, end=end):
        s.add_pair(index, frames)
    return s


@pytest.fixture(scope="module")
def session(engine):  # noqa: F811
    return fill(engine, 58)


def memory_logits(session, token_ids):
    """Logits at each position while feeding a fixed continuation."""
    head, saved = session.engine.model.lm_head, session.state.save()
    hidden = [session.extend_text(session.question_ids(QUESTION))[:, -1]]
    for token in token_ids[:-1]:
        hidden.append(session.extend_text(torch.tensor([[token]], device="cuda"))[:, -1])
    session.state.restore(saved)
    return torch.cat([head(h).float() for h in hidden])


def assert_close(expected, actual):
    p, q = expected.log_softmax(-1), actual.log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1).mean().item()
    top2 = expected.topk(2).values
    flipped = expected.argmax(-1) != actual.argmax(-1)
    margins = (top2[:, 0] - top2[:, 1])[flipped]
    print(f"mean KL {kl:.5f}, flips {flipped.sum().item()} at margins {margins.tolist()}")
    assert kl < 0.005 and (margins <= 0.25).all()


@pytest.mark.parametrize("start,end", [(0, 10), (0, 58), (28, 58)])
@torch.inference_mode()
def test_matches_full_prefill(engine, session, start, end):  # noqa: F811
    """Growing the state pair by pair, or restarting it, matches one big prefill."""
    s = session if (start, end) == (0, 58) else fill(engine, end)
    if start:
        s.restart(start)
    wanted = pair_range(start, end, 2)
    ids = s.ask(QUESTION, start, end, max_new_tokens=32).token_ids
    inputs = s.build_inputs(QUESTION, wanted)
    assert s.state.length + s.question_ids(QUESTION).shape[1] == inputs["input_ids"].shape[1]
    vision = torch.cat([s.pairs[p] for p in wanted])
    assert_close(logits_along(engine, inputs, ids, vision=vision), memory_logits(s, ids))


@torch.inference_mode()
def test_questions_leave_no_trace(engine):  # noqa: F811
    """Bit-exact: a stream that was asked questions equals one that was not."""
    quiet, asked = fill(engine, 6), fill(engine, 3)
    first = asked.ask_memory(QUESTION, max_new_tokens=16).token_ids
    asked.ask_memory("Is there a dog? Answer yes or no.", max_new_tokens=16)
    assert asked.ask_memory(QUESTION, max_new_tokens=16).token_ids == first
    for index, frames in stream_pairs(CLIP, start=3, end=6):
        asked.add_pair(index, frames)
    assert (quiet.state.length, quiet.state.next_position) == (
        asked.state.length, asked.state.next_position)
    for a, b in zip(sum(quiet.state.tensors(), []), sum(asked.state.tensors(), []), strict=True):
        assert torch.equal(a, b)


@torch.inference_mode()
def test_rollback_needs_the_copy(engine):  # noqa: F811
    """Guards the test above: a question really does change the linear state."""
    s = fill(engine, 3)
    before = [t.clone() for t in s.state.tensors()[0]]
    s.extend_text(s.question_ids(QUESTION))
    assert not any(torch.equal(a, b) for a, b in zip(before, s.state.tensors()[0]))


def test_limits(engine):  # noqa: F811
    from streamvl.memory import MemorySession
    with pytest.raises(KeyError):
        MemorySession(engine).ask_memory(QUESTION)
    s = fill(engine, 2)
    s.max_tokens = s.state.length + 10
    with pytest.raises(RuntimeError, match="full"):
        s.ask_memory(QUESTION)
    with pytest.raises(KeyError):
        s.restart(50)


@torch.inference_mode()
def test_pausing_changes_neither_answer_nor_memory(engine):  # noqa: F811
    """Bit-exact: frames arriving mid-answer behave as if the two were separate."""
    from streamvl.memory import Answer
    quiet, live = fill(engine, 9), fill(engine, 4)
    expected = live.ask_memory(QUESTION, max_new_tokens=24).token_ids
    arriving = stream_pairs(CLIP, start=4, end=9)
    answer = Answer(live, QUESTION, max_new_tokens=24)
    while not answer.done:
        answer.step()
        if len(answer.token_ids) in (1, 5, 6, 15) and not answer.done:
            answer.pause()
            live.add_pair(*next(arriving))
            answer.resume()
    assert answer.token_ids == expected
    for pair in arriving:
        live.add_pair(*pair)
    assert quiet.state.length == live.state.length
    for a, b in zip(sum(quiet.state.tensors(), []), sum(live.state.tensors(), []), strict=True):
        assert torch.equal(a, b)


def assert_same_state(a, b):
    assert (a.state.length, a.state.next_position) == (b.state.length, b.state.next_position)
    for x, y in zip(sum(a.state.tensors(), []), sum(b.state.tensors(), []), strict=True):
        assert torch.equal(x, y)


@torch.inference_mode()
def test_refresh_is_an_ordinary_pair_that_gets_undone(engine):  # noqa: F811
    """Bit-exact, both inside the refresh and after it, then as the stream goes on."""
    quiet, live, ahead = fill(engine, 4), fill(engine, 4), fill(engine, 5)
    index, frames = next(stream_pairs(CLIP, start=4, end=5))
    with live.refreshed((4.0, 4.5), frames, now=5) as timings:
        assert live.latest_stamp == ahead.latest_stamp
        assert_same_state(live, ahead)
        expected = ahead.ask_memory(QUESTION, max_new_tokens=16).token_ids
        assert live.ask_memory(QUESTION, max_new_tokens=16).token_ids == expected
        assert_same_state(live, ahead)
    assert {"save", "vision", "language", "restore"} <= set(timings)
    assert_same_state(live, quiet)
    assert live.newest == quiet.newest and list(live.pairs) == list(quiet.pairs)
    live.add_pair(index, frames)
    assert_same_state(live, ahead)


@torch.inference_mode()
def test_refresh_refuses_bad_times_and_survives_errors(engine):  # noqa: F811
    quiet, s = fill(engine, 4), fill(engine, 4)  # newest remembered sample is at 3.5 s
    _, frames = next(stream_pairs(CLIP, start=4, end=5))
    for times, now in (((4.0, 4.5), 4.5), ((4.5, 5.0), 4.8), ((3.0, 4.0), 5), ((4.5, 4.0), 5)):
        with pytest.raises(ValueError):
            with s.refreshed(times, frames, now):
                pass
    with pytest.raises(RuntimeError, match="during a refresh"):
        with s.refreshed((4.0, 4.5), frames, now=5):
            s.add_pair(4, frames)
    with pytest.raises(RuntimeError, match="full"):
        s.max_tokens = s.state.length + 10
        with s.refreshed((4.0, 4.5), frames, now=5):
            pass
    assert_same_state(s, quiet)
