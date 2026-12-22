"""Replay video at real-time speed with questions arriving throughout.

Both policies replay the same seconds from the same starting memory. Decoding
runs ahead in the feeder thread, as if a camera delivered raw frames, so it is
not part of the lag.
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
from streamvl.live import replay
from streamvl.memory import Answer, MemorySession
from streamvl.video import stream_pairs

SHORT = ("What is the person doing right now? Answer in one short sentence.", 24)
LONG = ("Describe step by step, in detail, everything the person has done so far.", 240)


def percentile(samples, q):
    return sorted(samples)[round(q * (len(samples) - 1))]


def summarize(log, fps):
    """Lag is how old the newest frame in memory is, sampled every 10 ms."""
    lags, newest, finished = [], -1 / fps, sorted(log.pairs, key=lambda p: p[2])
    end = finished[-1][0]
    for tick in range(int(end * 100)):
        while finished and finished[0][2] <= tick / 100:
            newest = finished.pop(0)[0]
        lags.append(tick / 100 - newest)
    gaps = [b - a for q in log.questions for a, b in zip(q["tokens"], q["tokens"][1:])]
    return {
        "ttft_ms": [1e3 * (q["tokens"][0] - q["arrival"]) for q in log.questions],
        "token_gap_ms": [1e3 * g for g in gaps],
        "pair_delay_ms": [1e3 * (f - a) for a, _, f in log.pairs],
        "ingest_ms": [1e3 * (f - s) for _, s, f in log.pairs],
        "lag_s": {"p50": percentile(lags, .5), "p95": percentile(lags, .95), "max": max(lags)},
        "answer_s": [q["tokens"][-1] - q["tokens"][0] for q in log.questions],
        "max_queue": log.max_queue, "dropped": len(log.dropped),
        "busy": log.busy / log.seconds}


def switch_cost(session, tokens=40, reps=20):
    """Milliseconds to pause and resume an answer `tokens` long."""
    answer = Answer(session, LONG[0], tokens + 1)
    for _ in range(tokens):
        answer.step()
        if answer.done:
            return None
    samples = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        answer.pause()
        answer.resume()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    while not answer.done:
        answer.step()
    return statistics.median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--history", type=int, nargs="+", default=[10],
                        help="seconds already in memory when replay starts")
    parser.add_argument("--seconds", type=int, default=45, help="length of each replay")
    parser.add_argument("--every", type=float, default=4.3, help="seconds between questions")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    engine = Engine()
    warm = MemorySession(engine)
    for index, frames in stream_pairs(args.video, end=4):
        warm.add_pair(index, frames)
    switch_cost(warm, 5)
    del warm

    # Short and long questions alternate; the odd interval varies their phase.
    arrivals = [2.3 + i * args.every for i in range(int((args.seconds - 2.3) / args.every))]
    questions = [(t, *(LONG if i % 2 else SHORT)) for i, t in enumerate(arrivals)]
    session, runs = MemorySession(engine), []
    for history in sorted(args.history):
        for index, frames in stream_pairs(args.video, start=session.newest + 1, end=history):
            session.add_pair(index, frames)
        start, switch = session.state.save(), switch_cost(session)
        for policy in ("finish", "interleave"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            source = stream_pairs(args.video, start=history, end=history + args.seconds)
            log = replay(session, source, questions, policy)
            runs.append({"history": history, "policy": policy, "switch_ms": switch,
                         **summarize(log, session.fps),
                         "peak_allocated": torch.cuda.max_memory_allocated(),
                         "peak_reserved": torch.cuda.max_memory_reserved(),
                         "questions": log.questions, "pairs": log.pairs})
            session.state.restore(start)  # rewind for the next policy
            for pair in [p for p in session.pairs if p >= history]:
                del session.pairs[pair]
            session.newest = history - 1

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    path = args.out / f"realtime-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"commit": commit, "revision": REVISION,
                                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                "args": {k: str(v) for k, v in vars(args).items()},
                                "runs": runs}, indent=1))

    for run in runs:
        tokens = [len(q["tokens"]) for q in run["questions"]]
        print(f"\n{run['history']} s of history, {run['policy']}: {len(tokens)} questions, "
              f"{len(run['pairs'])} pairs, answers of {min(tokens)}-{max(tokens)} tokens")
        for name, key in (("first token", "ttft_ms"), ("gap between tokens", "token_gap_ms"),
                          ("pair: captured to remembered", "pair_delay_ms"),
                          ("pair: GPU work", "ingest_ms")):
            v = run[key]
            print(f"  {name:<30}p50 {statistics.median(v):7.1f}  p95 {percentile(v, .95):7.1f}"
                  f"  max {max(v):7.1f} ms  n={len(v)}")
        lag = run["lag_s"]
        print(f"  {'age of newest remembered frame':<30} p50 {lag['p50']:.2f}  p95 {lag['p95']:.2f}"
              f"  max {lag['max']:.2f} s")
        print(f"  longest answer {max(run['answer_s']):.2f} s, queue up to {run['max_queue']}, "
              f"dropped {run['dropped']}, busy {run['busy']:.0%}, pause+resume "
              f"{run['switch_ms'] or float('nan'):.2f} ms, peak GPU {run['peak_allocated'] / 1e9:.1f} GB "
              f"allocated, {run['peak_reserved'] / 1e9:.1f} reserved")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
