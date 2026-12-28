"""python3 scripts/token_budgets_report.py <results folder> [<more folders with other arms>]

Checks every record, then prints the post's token budget table as CSV and the cosine comparison.
Intervals come from resampling whole videos.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.token_budgets import plan, verify

# Names used by the original runs.
OLD = {"fresh": "keep220", "fixed": "keep124"}
COLUMNS = ("keep_after_first", "visual_tokens", "removed_pct", "accuracy_pct", "delta_pp", "low95_pp",
           "high95_pp", "prefill_s", "estimated_total_s", "prefill_speedup", "estimated_speedup", "peak_allocated_GB")


def load(folders):
    """{arm: [(decode, vision, run) per video]}, in one order of videos."""
    groups, parts = plan()
    arms = {}
    for folder in folders:
        for j, videos in enumerate(parts):
            for i, v in enumerate(videos):
                row = json.loads((folder / str(j) / f"{i:03}.json").read_text())
                row["runs"] = {OLD.get(a, a): r for a, r in row["runs"].items()}
                verify(row, groups[v])
                for a, r in row["runs"].items():
                    arms.setdefault(a, {}).setdefault(v, (row["decode"], row["vision"], r))
    order = [v for videos in parts for v in videos]
    return {a: [got[v] for v in order] for a, got in arms.items()}


def summarize(arms):
    n = len(arms["keep220"])
    pick = np.random.default_rng(0).integers(0, n, size=(20000, n), dtype=np.int32)
    asked = np.array([len(r["answers"]) for _, _, r in arms["keep220"]], float)
    score = {a: np.array([100 * sum(x[4] for x in r["answers"]) for _, _, r in got]) for a, got in arms.items()}

    def difference(a, b):
        d = score[a] - score[b]
        spread = d[pick].sum(1) / asked[pick].sum(1)
        return [d.sum() / asked.sum(), *np.percentile(spread, [2.5, 97.5])]

    # Decoding and vision are the same work for every arm, so all arms share keep220's times.
    before = sum(d + e for d, e, _ in arms["keep220"])
    rows = {}
    for a, got in arms.items():
        rows[a] = dict(visual=sum(sum(r["counts"]) for _, _, r in got),
                       accuracy=score[a].sum() / asked.sum(), minus_all=difference(a, "keep220"),
                       prefill=sum(r["select"] + r["append"] for _, _, r in got),
                       total=before + sum(r["seconds"] for _, _, r in got),
                       peak=max(r["peak"] for _, _, r in got) / 1e9)
    cosine = difference("cosine", "random") if {"cosine", "random"} <= set(arms) else None
    return rows, cosine


def main(folders):
    rows, cosine = summarize(load(folders))
    every, out = rows["keep220"], csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(COLUMNS)
    for a in sorted(rows, key=lambda a: -rows[a]["visual"]):
        r = rows[a]
        out.writerow([a.removeprefix("keep"), r["visual"], *(round(float(x), 6) for x in (
            100 * (1 - r["visual"] / every["visual"]), r["accuracy"], *r["minus_all"], r["prefill"], r["total"],
            every["prefill"] / r["prefill"], every["total"] / r["total"], r["peak"]))])
    if cosine:
        print("cosine minus random, points:", [round(float(x), 2) for x in cosine])


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
