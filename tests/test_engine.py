"""Needs CUDA, the model weights and STREAMVL_CLIP, the path of any 16:9 video of a minute or more."""
import os
from pathlib import Path

import pytest
import torch

from streamvl.video import load_window

CLIP = Path(os.environ.get("STREAMVL_CLIP", ""))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not CLIP.is_file(),
                                reason="needs CUDA and STREAMVL_CLIP")


@pytest.fixture(scope="session")
def engine():
    from streamvl.engine import Engine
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
    inputs = engine.preprocess(frames, indices, 2, question).to("cuda")
    theirs = engine.model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                   eos_token_id=sorted(engine.stop_ids))
    assert ours.token_ids == theirs[0, inputs["input_ids"].shape[1]:].tolist()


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
    from streamvl.engine import use_linear_attention
    question = "Describe what happens."
    frames, indices, _ = load_window(CLIP, start, end)
    inputs = engine.preprocess(frames, indices, 2, question).to("cuda")
    try:
        use_linear_attention("reference")
        ids = engine.answer(CLIP, question, start, end, max_new_tokens=32).token_ids
        expected = logits_along(engine, inputs, ids)
        use_linear_attention("fla")
        actual = logits_along(engine, inputs, ids)
    finally:
        use_linear_attention("fla")
    p, q = expected.log_softmax(-1), actual.log_softmax(-1)
    assert (p.exp() * (p - q)).sum(-1).mean() < 0.005
    top2 = expected.topk(2).values
    flipped = expected.argmax(-1) != actual.argmax(-1)
    assert ((top2[:, 0] - top2[:, 1])[flipped] <= 0.25).all()


def test_fast_linear_attention_is_installed():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from streamvl.engine import KERNELS
    fast = KERNELS["fla"]["torch_chunk_gated_delta_rule"]
    cells = [c.cell_contents for c in fast.__closure__]
    assert any(c is chunk_gated_delta_rule for c in cells)
