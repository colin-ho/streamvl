"""Summarize an exported STAGE_REPORT, weighting by elapsed time."""
import json
from collections import Counter
from pathlib import Path
import sys


def summarize(report):
    if not report["exact_match"]:
        raise ValueError("control mismatch")
    seconds = report["seconds"]
    totals = Counter()
    for video in report["videos"]:
        totals.update(video["ms"])
    total = seconds["profile"] * 1000
    totals["outside_video_loop"] = total - sum(totals.values())
    if totals["outside_video_loop"] < -0.001:
        raise ValueError("stages exceed wall time")
    return totals, total


def main(filename):
    report = json.loads(Path(filename).read_text())
    times, total = summarize(report)
    print("Control %.3f s, profile %.3f s" % (report["seconds"]["control"], total/1000))
    for name, ms in times.most_common():
        print(f"{name:24s} {ms/1000:8.3f} s {ms/total:6.2%}")
    work = sum(row["decode_worker_ms"] for row in report["videos"])
    print(f"Concurrent decoder work (excluded from total) {work/1000:.3f} s")
    for row in report["videos"]:
        t = row["ms"]
        print(row["video"], row["groups"], "groups",
              f'{(t["prefill_host"]+t["prefill_drain"])/row["total_ms"]:.2%} prefill')


if __name__ == "__main__":
    main(sys.argv[1])
