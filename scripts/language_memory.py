"""Response time against history length, with and without language-state reuse.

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
from streamvl.memory import MemorySession
from streamvl.video import stream_pairs


def p95(samples):
    return sorted(samples)[round(.95 * (len(samples) - 1))]


def time_ms(run, reps=10):
    samples = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("question")
    parser.add_argument("--history", type=int, nargs="+", default=[10, 30, 58],
                        help="seconds of video at which to stop and ask")
    parser.add_argument("--reprefill-up-to", type=int, default=300,
                        help="also time a full prefill for histories up to this long")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    engine = Engine()
    session = MemorySession(engine)
    for index, frames in stream_pairs(args.video, end=4):
        session.add_pair(index, frames)
    session.ask_memory(args.question)
    session.ask(args.question, 0, 4)

    session, ingest, rows = MemorySession(engine), [], []
    torch.cuda.reset_peak_memory_stats()
    previous = time.perf_counter()
    for index, frames in stream_pairs(args.video, end=max(args.history)):
        decode = (time.perf_counter() - previous) * 1e3
        ingest.append({"decode_video": decode, **session.add_pair(index, frames)})
        seconds = index + 1
        if seconds in args.history:
            peak = torch.cuda.max_memory_allocated()
            ask = lambda: session.ask_memory(args.question, args.max_new_tokens)
            ask()
            memory = [ask() for _ in range(args.reps)]
            saved = session.state.save()
            linear, full = session.state.tensors()
            row = {"seconds": seconds, "tokens": session.state.length,
                   "save_ms": time_ms(session.state.save),
                   "restore_ms": time_ms(lambda: session.state.restore(saved)),
                   "linear_bytes": sum(t.nbytes for t in linear),
                   "full_bytes": sum(t.nbytes for t in full), "ingest_peak_bytes": peak,
                   "answer": memory[0].text, "ttft_ms": [r.ttft_ms for r in memory],
                   "step_ms": [s for r in memory for s in r.step_ms]}
            del saved, linear, full
            if seconds <= args.reprefill_up_to:
                again = lambda: session.ask(args.question, 0, seconds, args.max_new_tokens)
                again()
                runs = [again() for _ in range(args.reps if seconds < 100 else 3)]
                row["reprefill_ttft_ms"] = [r.ttft_ms for r in runs]
                row["reprefill_answer"] = runs[0].text
            rows.append(row)
            torch.cuda.reset_peak_memory_stats()
        previous = time.perf_counter()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    path = args.out / f"language-memory-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "commit": commit, "revision": REVISION, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "args": {k: str(v) for k, v in vars(args).items()},
        "ingest": ingest, "history": rows}, indent=2))

    print("ingest near each history length, p50 ms per second of video")
    for row in rows:
        near = ingest[max(0, row["seconds"] - 30):row["seconds"]]
        total = statistics.median(sum(i.values()) for i in near)
        print(f"{row['seconds']:>6} s  language {statistics.median(i['language'] for i in near):6.1f}"
              f"  total {total:6.1f}  ({total / 10:.1f}% of real time)"
              f"  peak GPU {row['ingest_peak_bytes'] / 1e9:.1f} GB")
    print(f"\n{'history':>8}{'tokens':>9}{'TTFT p50':>10}{'p95':>7}{'reprefill':>11}"
          f"{'per token':>11}{'save':>7}{'restore':>9}{'linear MB':>11}{'full MB':>9}")
    for row in rows:
        old = row.get("reprefill_ttft_ms")
        print(f"{row['seconds']:>6} s{row['tokens']:>9}{statistics.median(row['ttft_ms']):>10.1f}"
              f"{p95(row['ttft_ms']):>7.1f}{statistics.median(old) if old else float('nan'):>11.1f}"
              f"{statistics.median(row['step_ms']):>11.1f}{row['save_ms']:>7.2f}"
              f"{row['restore_ms']:>9.2f}{row['linear_bytes'] / 1e6:>11.1f}{row['full_bytes'] / 1e6:>9.1f}")
        print(f"          memory:    {row['answer'][:120]!r}")
        if old:
            print(f"          reprefill: {row['reprefill_answer'][:120]!r}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
