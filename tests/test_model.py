"""The model, its attention and its caches. All but one test need CUDA, the model weights and STREAMVL_CLIP,
the path of any 16:9 video of a minute or more."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.cache_utils import DynamicLayer

from streamvl.engine import KERNELS, Engine, GrowingLayer, long_history_attention, use_linear_attention
from streamvl.session import Answer, MemorySession
from streamvl.video import load_window, pair_range, stream_pairs

CLIP = Path(os.environ.get("STREAMVL_CLIP", ""))
QUESTION = "Describe what happens."
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@needs_cuda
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


# ---- uncached requests

@pytest.fixture(scope="module")
def engine():
    if not torch.cuda.is_available() or not CLIP.is_file():
        pytest.skip("needs CUDA and STREAMVL_CLIP")
    return Engine()


def test_token_count_and_timestamps(engine):
    frames, indices, _ = load_window(CLIP, 28, 38)
    inputs = engine.preprocess(frames, indices, 2, "What is happening?")
    assert inputs["video_grid_thw"].tolist() == [[10, 22, 40]]
    video_id = engine.model.config.video_token_id
    assert (inputs["input_ids"] == video_id).sum() == 2200
    prompt = engine.processor.tokenizer.decode(inputs["input_ids"][0])
    assert "<28.2 seconds>" in prompt and "<37.2 seconds>" in prompt


@pytest.mark.parametrize("start,end,question", [
    (28, 38, "Describe what the person is doing in detail."),
    (42, 50, "What objects are visible?"),
])
def test_matches_hugging_face_generate(engine, start, end, question):
    ours = engine.answer(CLIP, question, start, end, max_new_tokens=48)
    frames, indices, _ = load_window(CLIP, start, end)
    inputs = engine.preprocess(frames, indices, 2, QUESTION).to("cuda")
    theirs = engine.model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                   eos_token_id=sorted(engine.stop_ids))
    assert ours.token_ids == theirs[0, inputs["input_ids"].shape[1]:].tolist()


def assert_close(expected, actual):
    p, q = expected.log_softmax(-1), actual.log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1).mean().item()
    top2 = expected.topk(2).values
    flipped = expected.argmax(-1) != actual.argmax(-1)
    margins = (top2[:, 0] - top2[:, 1])[flipped]
    print(f"mean KL {kl:.5f}, flips {flipped.sum().item()} at margins {margins.tolist()}")
    assert kl < 0.005 and (margins <= 0.25).all()


def logits_along(engine, inputs, token_ids, vision=None):
    """Logits at each position while feeding a fixed continuation."""
    head, seen = engine.model.lm_head, []
    hook = head.register_forward_hook(lambda _m, _i, out: seen.append(out[0].float()))
    try:
        vision = engine.encode_vision(inputs) if vision is None else vision
        cache, _ = engine.prefill(inputs, vision)
        for token in token_ids[:-1]:
            engine.step(torch.tensor(token, device="cuda"), cache)
    finally:
        hook.remove()
    return torch.stack(seen)


@pytest.mark.parametrize("start,end", [(28, 38), (0, 58)])
@torch.inference_mode()
def test_fast_linear_attention_matches_reference(engine, start, end):
    """Compare probabilities, not text: greedy text flips on exact bf16 ties.

    The reference differs from itself by a mean KL of up to 0.002 when only its
    chunk size changes, so that is the noise floor these limits sit above.
    """
    frames, indices, _ = load_window(CLIP, start, end)
    inputs = engine.preprocess(frames, indices, 2, QUESTION).to("cuda")
    try:
        use_linear_attention("reference")
        ids = engine.answer(CLIP, QUESTION, start, end, max_new_tokens=32).token_ids
        expected = logits_along(engine, inputs, ids)
        use_linear_attention("fla")
        actual = logits_along(engine, inputs, ids)
    finally:
        use_linear_attention("fla")
    assert_close(expected, actual)


@needs_cuda
def test_fast_linear_attention_is_installed():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    fast = KERNELS["fla"]["torch_chunk_gated_delta_rule"]
    cells = [c.cell_contents for c in fast.__closure__]
    assert any(c is chunk_gated_delta_rule for c in cells)


# ---- cached sessions

def assert_same_state(a, b):
    assert (a.state.length, a.state.next_position) == (b.state.length, b.state.next_position)
    for x, y in zip(sum(a.state.tensors(), []), sum(b.state.tensors(), []), strict=True):
        assert torch.equal(x, y)


def fill(engine, end, **kwargs):
    s = MemorySession(engine, **kwargs)
    for index, frames in stream_pairs(CLIP, end=end):
        s.add_pair(index, frames)
    return s


@pytest.fixture(scope="module")
def session(engine):
    return fill(engine, 58)


def memory_logits(session, token_ids):
    """Logits at each position while feeding a fixed continuation."""
    head, saved = session.engine.model.lm_head, session.state.save()
    hidden = [session.extend_text(session.question_ids(QUESTION))[:, -1]]
    for token in token_ids[:-1]:
        hidden.append(session.extend_text(torch.tensor([[token]], device="cuda"))[:, -1])
    session.state.restore(saved)
    return torch.cat([head(h).float() for h in hidden])


@pytest.mark.parametrize("start,end", [(28, 38), (31, 41), (0, 58)])
@torch.inference_mode()
def test_matches_uncached(engine, session, start, end):
    frames, indices, _ = load_window(CLIP, start, end)
    full = engine.preprocess(frames, indices, 2, QUESTION).to("cuda")
    wanted = pair_range(start, end, 2)
    cached = session.build_inputs(QUESTION, wanted)
    for key, value in cached.items():
        assert torch.equal(value, full[key]), key

    ids = engine.answer(CLIP, QUESTION, start, end, max_new_tokens=32).token_ids
    expected = logits_along(engine, full, ids)
    actual = logits_along(engine, cached, ids,
                          vision=torch.cat([session.pairs[p] for p in wanted]))
    assert_close(expected, actual)


def test_refuses_pairs_it_has_not_seen(engine):
    s = fill(engine, 5, max_pairs=3)
    _, frames = next(stream_pairs(CLIP, start=4, end=5))
    assert list(s.pairs) == [2, 3, 4]
    with pytest.raises(KeyError):  # evicted
        s.ask("What is this?", 0, 4)
    with pytest.raises(KeyError):  # future
        s.ask("What is this?", 3, 6)
    with pytest.raises(ValueError, match="arrived after"):
        s.add_pair(4, frames)


@pytest.mark.parametrize("end", [10, 58])
@torch.inference_mode()
def test_matches_full_prefill(engine, session, end):
    """Growing the state pair by pair matches one big prefill."""
    s, wanted = session if end == 58 else fill(engine, end), list(range(end))
    ids = s.ask(QUESTION, 0, end, max_new_tokens=32).token_ids
    inputs = s.build_inputs(QUESTION, wanted)
    assert s.state.length + s.question_ids(QUESTION).shape[1] == inputs["input_ids"].shape[1]
    vision = torch.cat([s.pairs[p] for p in wanted])
    assert_close(logits_along(engine, inputs, ids, vision=vision), memory_logits(s, ids))


@torch.inference_mode()
def test_questions_leave_no_trace(engine):
    """Bit-exact: a stream that was asked questions equals one that was not."""
    quiet, asked = fill(engine, 6), fill(engine, 3)
    first = asked.ask_memory(QUESTION, max_new_tokens=16).token_ids
    asked.ask_memory("Is there a dog? Answer yes or no.", max_new_tokens=16)
    assert asked.ask_memory(QUESTION, max_new_tokens=16).token_ids == first
    for index, frames in stream_pairs(CLIP, start=3, end=6):
        asked.add_pair(index, frames)
    assert_same_state(quiet, asked)


@torch.inference_mode()
def test_rollback_needs_the_copy(engine):
    """Guards the test above: a question really does change the linear state."""
    s = fill(engine, 3)
    before = [t.clone() for t in s.state.tensors()[0]]
    s.extend_text(s.question_ids(QUESTION))
    assert not any(torch.equal(a, b) for a, b in zip(before, s.state.tensors()[0]))


def test_limits(engine):
    with pytest.raises(KeyError):
        MemorySession(engine).ask_memory(QUESTION)
    s = fill(engine, 2)
    s.max_tokens = s.state.length + 10
    with pytest.raises(RuntimeError, match="full"):
        s.ask_memory(QUESTION)


@torch.inference_mode()
def test_pausing_changes_neither_answer_nor_memory(engine):
    """Bit-exact: frames arriving mid-answer behave as if the two were separate."""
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
    assert_same_state(quiet, live)


@torch.inference_mode()
def test_refresh_is_an_ordinary_pair_that_gets_undone(engine):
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
def test_refresh_refuses_bad_times_and_survives_errors(engine):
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
