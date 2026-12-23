"""Summarize both paired trials. Usage: python3 scripts/batch_report.py <json>."""
import json
from pathlib import Path
import sys


def summarize(rows):
    if len(rows) != 2 or [list(r["size"] for r in b["runs"]) for b in rows] != [[1, 4], [4, 1]]:
        raise ValueError("expected both blocks in counterbalanced order")
    videos = [v for b in rows for v in b["videos"]]
    if len(set(videos)) != len(videos) or len(videos) != 9:
        raise ValueError("video overlap or missing video")
    for b in rows:
        c = b["comparison"]
        if c["answers"] != 4*b["questions"] or c["flips"] != len(c["changed"]):
            raise ValueError("incomplete comparison")
    def total(k):
        return sum(b["comparison"][k] for b in rows)
    if (sum(b["questions"] for b in rows), total("rotations")) != (40, 628):
        raise ValueError("unexpected sample size")
    by_size = {}
    for size in (1, 4):
        passes = [r for b in rows for r in b["runs"] if r["size"] == size]
        by_size[size] = dict(seconds=sum(r["seconds"] for r in passes),
                             peak_gb=max(r["peak_gb"] for r in passes),
                             reserved_gb=max(r["reserved_gb"] for r in passes),
                             accuracy=total(f"score{size}")/total("answers"))
    return dict(by_size=by_size, speedup=by_size[1]["seconds"]/by_size[4]["seconds"],
                agreement=1-total("flips")/total("rotations"), flips=total("flips"),
                changed_scores=total("score_changes"), answers=total("answers"),
                mean_abs_logit_diff=total("abs_sum")/total("logits"),
                max_abs_logit_diff=max(b["comparison"]["abs_max"] for b in rows))


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2))
