"""Time the confirmation path, checking every output against a control."""
import json
from pathlib import Path
import sys
from time import perf_counter

from token_reuse import evaluate, torch
from accuracy import Engine
from scripts.questions import questions
from stage_timer import StageTimer


def main(out):
    sb = [q for q in questions("sb101") if q["video"] == "101"]
    ovo = [q for q in questions("ovo") if q["video"] in
           {"AutoEvalMetaData/101.mp4", "AutoEvalMetaData/106.mp4"}]
    items = sb + ovo
    if len(sb) != 5 or len(ovo) != 9:
        raise ValueError("unexpected profile sample")
    print("DEVICE", torch.cuda.get_device_name(), flush=True)
    engine = Engine()
    timer = StageTimer(torch.cuda.synchronize)
    durations = {}
    for name in ("warmup", "control", "profile"):
        print("Starting", name, flush=True)
        start = perf_counter()
        evaluate([min(sb, key=lambda q: q["time"])] if name == "warmup" else items,
                 out / name, "profile", "confirm", engine=engine, prefill_groups=1,
                 timer=timer if name == "profile" else None)
        torch.cuda.synchronize()
        durations[name] = perf_counter() - start
        print("Elapsed", name, durations[name], flush=True)
    if (out / "control").read_bytes() != (out / "profile").read_bytes():
        raise RuntimeError("instrumented results diverged from control")
    if len(timer.rows) != 3:
        raise RuntimeError("incomplete profile")
    report = dict(seconds=durations, videos=timer.rows, exact_match=True)
    (out / "profile.json").write_text(json.dumps(report, indent=2))
    print("STAGE_REPORT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
