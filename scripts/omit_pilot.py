"""Small paired test. No future frames influence a selection or prefill."""
import json
from time import perf_counter
from token_reuse import torch, by_cosine, by_chance
from accuracy import Engine, MemorySession, Scorer
from scripts.prefill_chunks import chunks
from scripts.questions import questions, path
from scripts.streamingbench import decode_grid, pairs

POLICIES = ("fresh", "reuse", "omit", "random")
OVO = ("AutoEvalMetaData/101.mp4", "AutoEvalMetaData/111.mp4",
       "OpenEQA/017-hm3d-Dd4bFSTQ8gi.mp4",
       "Ego4D/video/15929976-8630-46c5-ae6b-84a4dacd2634.mp4")


def barrier():
    torch.cuda.synchronize()
    return perf_counter()


def run(engine, scorer, qs, mode):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    video = qs[0]["video"]
    start = barrier()
    n = pairs(qs[-1]["time"], 2)
    frames = decode_grid(path(qs[0]), n*2, 2)
    session = MemorySession(engine, fps=2, max_pairs=1)
    choose = by_cosine(.80)
    counts, answers, actual = [], [], []
    random_mask = by_chance(counts, 0, video, .80)
    prior = None
    prefill = 0.
    for q in qs:
        target = pairs(q["time"], 2)
        for ix in chunks(session.newest+1, target, 4):
            fresh = [session._encode_pair(frames[2*i:2*i+2])[0] for i in ix]
            t0 = perf_counter()
            selected, keep = [], []
            for i, x in zip(ix, fresh, strict=True):
                if len(x) != 220:
                    raise ValueError("unexpected visual grid")
                if mode in ("fresh", "identity"):
                    selected.append(x)
                    if mode == "identity":
                        keep.append(torch.ones(len(x), dtype=torch.bool))
                    continue
                skip = (choose(i, prior, x) if prior is not None else
                        torch.zeros(len(x), dtype=torch.bool, device=x.device))
                prior = torch.where(skip[:, None], prior, x) if prior is not None else x
                selected.append(prior if mode == "reuse" else x)
                if mode == "random":
                    counts.append(int(skip.sum()))
                    if i:
                        skip = random_mask(i, prior, x)
                keep.append(~skip)
            mask = torch.stack(keep) if keep and mode != "reuse" else None
            if session.state.length == 0:
                session.memory_start = 0
            session._append([session.stamp(i) for i in ix], selected, keep_visual=mask)
            session.newest = ix.stop - 1
            prefill += barrier() - t0
            if mode in ("reuse", "omit", "random"):
                actual.extend((220-torch.stack(keep).sum(1)).tolist())
        state = session.state
        prompt = (f"Question time: {q['time']:g} seconds. Latest video pair: "
                  f"{session.latest_stamp}. {q['question']}")
        got = scorer.ask(session, q, prompt)
        answers.append(dict(id=q["id"], kind=q["kind"], score=got["score"],
                            logits=got["letter_logits"], length=state.length,
                            position=state.next_position))
    elapsed = barrier() - start
    if mode == "random":
        assert counts == actual
    counts = actual
    linear, kv = state.tensors()
    return dict(mode=mode, seconds=elapsed, prefill=prefill, groups=n,
                visual=n*220-(sum(counts) if mode in ("omit","random") else 0),
                peak=torch.cuda.max_memory_allocated(), kv=sum(t.nbytes for t in kv),
                linear=sum(t.nbytes for t in linear), answers=answers, counts=counts)


def check(results):
    d = {r["mode"]: r for r in results}
    counts = d["omit"]["counts"]
    assert len(counts) == d["fresh"]["groups"] and counts[0] == 0
    assert counts == d["random"]["counts"] == d["reuse"]["counts"]
    for mode, r in d.items():
        for a, b in zip(d["fresh"]["answers"], r["answers"], strict=True):
            assert (a["id"], a["position"]) == (b["id"], b["position"])
            assert a["length"] >= b["length"]
        assert d["fresh"]["answers"][-1]["length"] - r["answers"][-1]["length"] == (
            d["fresh"]["visual"] - r["visual"])
        del r["counts"]


@torch.inference_mode()
def main():
    print("DEVICE", torch.cuda.get_device_name(), flush=True)
    engine = Engine()
    scorer = Scorer(engine)
    items = questions("sb101") + questions("ovo")
    def sample(video):
        end = 119 if video in OVO else 115
        qs = sorted((q for q in items if q["video"] == video and q["time"] <= end),
                    key=lambda q:q["time"])
        assert qs
        return qs
    # Check a partially kept group and a fully omitted one against the
    # dense token layout before any model timing.
    session = MemorySession(engine, fps=2, max_pairs=1)
    frames = decode_grid(path(sample("101")[0]), 2, 2)
    x = session._encode_pair(frames)[0]
    stamps = [session.stamp(i) for i in range(2)]
    captured = []
    session.state.extend = lambda *args: captured.append(args)
    session._append(stamps, [x, x])
    mask = torch.zeros(2, 220, dtype=torch.bool)
    mask[0, ::3] = True
    session._append(stamps, [x, x], keep_visual=mask)
    ids = torch.tensor(session._encode_text(session._head + "".join(map(session.pair_text, stamps))))
    select = ids != engine.model.config.video_token_id
    select[~select] = mask.flatten()
    (full, pos, step), (sparse, kept, advance) = captured
    assert step == advance and torch.equal(pos[..., select], kept)
    assert torch.equal(full[:, select], sparse)
    del session, captured, full, sparse, x
    print("PASS sparse coordinates and empty group", flush=True)
    warm = sample("101")[:1]
    a, b = [run(engine, scorer, warm, mode) for mode in ("fresh","identity")]
    assert a["answers"] == b["answers"] and a["kv"] == b["kv"]
    print("PASS keep-all logits, prefix and KV", flush=True)
    for mode in ("omit", "reuse", "random"):
        run(engine, scorer, warm, mode)
    for j, video in enumerate(("101","102","103","122",*OVO)):
        qs = sample(video)
        k = j % 4
        results = []
        for mode in POLICIES[k:] + POLICIES[:k]:
            row = run(engine, scorer, qs, mode)
            print("DONE", j, mode, round(row["seconds"], 2), row["visual"], flush=True)
            results.append(row)
        check(results)
        for row in results:
            print("OMISSION", json.dumps(dict(video=video, **row)), flush=True)
    print("PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
