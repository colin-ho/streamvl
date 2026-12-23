"""Paired real-video pilot. Force Flash only for the first LM append."""
from contextlib import nullcontext
import json
from unittest.mock import patch
from omit_pilot import (torch, Engine, Scorer, MemorySession, questions, run,
                        barrier, POLICIES, OVO, check)
from torch.nn.attention import sdpa_kernel, SDPBackend


def trial(engine, scorer, qs, mode, backend):
    original = MemorySession._append
    trace = {}

    def append(session, *args, **kwargs):
        if session.state.length:
            return original(session, *args, **kwargs)
        if trace:
            raise RuntimeError("duplicate first append")
        before = barrier()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if backend == "flash" else nullcontext():
            original(session, *args, **kwargs)
        trace.update(first_ms=1000*(barrier()-before), first_tokens=session.state.length)

    with patch.object(MemorySession, "_append", append):
        row = run(engine, scorer, qs, mode)
    if not trace:
        raise RuntimeError("missing first append")
    return dict(row, backend=backend, video=qs[0]["video"], **trace)


@torch.inference_mode()
def main():
    print("DEVICE", torch.cuda.get_device_name(), torch.__version__, flush=True)
    engine = Engine()
    scorer = Scorer(engine)
    items = questions("sb101") + questions("ovo")
    def sample(video):
        end = 119 if video in OVO else 115
        return sorted((q for q in items if q["video"] == video and q["time"] <= end),
                      key=lambda q:q["time"])

    warm = sample("101")[:1]
    for backend in ("auto", "flash"):
        a, b = [trial(engine, scorer, warm, mode, backend) for mode in ("fresh","identity")]
        assert a["answers"] == b["answers"] and a["kv"] == b["kv"]
        for mode in ("omit", "reuse", "random"):
            trial(engine, scorer, warm, mode, backend)
        print("WARM keep-all verified", backend, flush=True)
    for j, video in enumerate(("101","102","103","122",*OVO)):
        qs = sample(video)
        k = j % 4
        results = {"auto":[], "flash":[]}
        for m, mode in enumerate(POLICIES[k:] + POLICIES[:k]):
            order = ("auto","flash") if (j//2+m)%2 == 0 else ("flash","auto")
            for backend in order:
                row = trial(engine, scorer, qs, mode, backend)
                print("DONE", j, mode, backend, round(row["first_ms"],1),
                      round(row["seconds"],2), flush=True)
                results[backend].append(row)
            a,b = (r[-1] for r in results.values())
            assert all(a[f] == b[f] for f in ("visual","first_tokens","counts","kv","groups"))
        for runs in results.values():
            check(runs)
            for row in runs:
                print("PAIRED",json.dumps(row),flush=True)
    print("COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
