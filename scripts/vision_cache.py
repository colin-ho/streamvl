"""Compare cached and uncached questions, and time the ingest work separately.

Ingest runs as fast as it can, not paced to real time, so this shows the cost
per second of video but not queueing or processing lag.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from streamvl.engine import REVISION, Engine
from streamvl.session import VideoSession
from streamvl.video import PAIR, stream_pairs


def p95(samples):
    return sorted(samples)[round(.95 * (len(samples) - 1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("question")
    parser.add_argument("--seconds", type=int, default=58)
    parser.add_argument("--windows", type=int, nargs="+", default=[10, 30, 58],
                        help="window lengths in seconds, all ending at --seconds")
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    engine = Engine()
    warm = VideoSession(engine, args.fps)
    for index, frames in stream_pairs(args.video, end=4, fps=args.fps):
        warm.add_pair(index, frames)
    warm.ask(args.question, 0, 4)

    session, ingest = VideoSession(engine, args.fps), []
    previous = time.perf_counter()
    for index, frames in stream_pairs(args.video, end=args.seconds, fps=args.fps):
        decode = (time.perf_counter() - previous) * 1e3
        ingest.append({"decode_video": decode, **session.add_pair(index, frames)})
        previous = time.perf_counter()

    windows = []
    for length in args.windows:
        span = (args.seconds - length, args.seconds)
        runs = {"uncached": lambda: engine.answer(args.video, args.question, *span, args.fps),
                "cached": lambda: session.ask(args.question, *span)}
        row = {"seconds": length}
        for name, run in runs.items():
            for _ in range(2):
                run()
            results = [run() for _ in range(args.reps)]
            row[name] = {"ttft_ms": [r.ttft_ms for r in results],
                         "stages_ms": [r.stages_ms for r in results],
                         "answer": results[0].text}
        windows.append(row)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    path = args.out / f"vision-cache-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "commit": commit, "revision": REVISION, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "args": {k: str(v) for k, v in vars(args).items()},
        "cache_bytes": session.cache_bytes, "ingest": ingest, "windows": windows}, indent=2))

    per_pair = PAIR / args.fps
    print(f"ingest, ms per pair ({per_pair:g} s of video, n={len(ingest)})")
    for stage in ingest[0]:
        samples = [i[stage] for i in ingest]
        print(f"  {stage:<14}{statistics.median(samples):>8.2f}  p95 {p95(samples):.2f}")
    totals = [sum(i.values()) for i in ingest]
    print(f"  {'total':<14}{statistics.median(totals):>8.2f}  p95 {p95(totals):.2f}, "
          f"{statistics.mean(totals) / per_pair / 10:.1f}% of real time")
    print(f"cache {session.cache_bytes / 1e6:.1f} MB for {args.seconds} s\n")
    print(f"{'window':>7}{'uncached p50':>14}{'p95':>8}{'cached p50':>12}{'p95':>8}{'speedup':>9}{'prefill':>9}")
    for row in windows:
        a, b = row["uncached"]["ttft_ms"], row["cached"]["ttft_ms"]
        prefill = statistics.median(s["prefill"] for s in row["cached"]["stages_ms"])
        print(f"{row['seconds']:>5} s{statistics.median(a):>14.1f}{p95(a):>8.1f}"
              f"{statistics.median(b):>12.1f}{p95(b):>8.1f}"
              f"{statistics.median(a) / statistics.median(b):>8.2f}x{prefill:>9.1f}")
        print(f"        uncached: {row['uncached']['answer'][:110]}")
        print(f"        cached:   {row['cached']['answer'][:110]}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
