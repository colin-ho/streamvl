"""Paired wall-time trial with counterbalanced order across two video sets."""
import json
from pathlib import Path
import sys
from time import perf_counter

from token_reuse import torch, evaluate
from accuracy import Engine
from scripts.questions import questions
from scripts.check_resume import POLICIES
from batch_compare import compare

SETS = [
    ["102", "103", "AutoEvalMetaData/326.mp4", "COIN/1-arcrelDCQ.mp4"],
    ["122", "AutoEvalMetaData/111.mp4", "OpenEQA/017-hm3d-Dd4bFSTQ8gi.mp4",
     "Ego4D/video/15929976-8630-46c5-ae6b-84a4dacd2634.mp4", "cross_task/88QX6nH21fw.mp4"],
]


def main(out):
    print("DEVICE", torch.cuda.get_device_name(), flush=True)
    items = questions("sb101") + questions("ovo")
    engine = Engine()

    def run(label, size, qs):
        file = out / f"{label}-{size}.jsonl"
        if file.exists():
            raise FileExistsError(file)
        print("START", label, size, len(qs), flush=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        evaluate(qs, file, "batch-eval", "confirm", engine=engine, prefill_groups=size)
        torch.cuda.synchronize()
        stats = dict(size=size, seconds=perf_counter()-start,
                     peak_gb=torch.cuda.max_memory_allocated()/1e9,
                     reserved_gb=torch.cuda.max_memory_reserved()/1e9)
        print("PASS", label, json.dumps(stats), flush=True)
        return stats, list(map(json.loads, file.read_text().splitlines()))

    warm = [min((q for q in items if q["video"] == "101"), key=lambda q: q["time"])]
    for size in (1, 4):
        run("warm", size, warm)
    results = []
    for i, videos in enumerate(SETS):
        qs = [q for q in items if q["video"] in videos]
        if {q["video"] for q in qs} != set(videos):
            raise ValueError("sample video missing")
        runs = {size: run(i, size, qs) for size in ((1, 4) if i == 0 else (4, 1))}
        expected = {(q["id"], p) for q in qs for p in POLICIES}
        comparison = compare(runs[1][1], runs[4][1], expected)
        row = dict(videos=videos, questions=len(qs), runs=[r[0] for r in runs.values()],
                   comparison=comparison)
        print("BATCH_RESULT", json.dumps(row), flush=True)
        results.append(row)
    (out / "report.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
