"""python3 scripts/lvbench_report.py <results folder>

Scores per cell and the comparisons fixed before the run, with video bootstrap intervals.
The folder holds questions.json, <run>/blind.json and <run>/recall/*.json; pass <run>.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.limits_report import interval

ROWS, COLUMNS = ("all", "drop44", "minute"), ("now", "later", "recent")
WINDOW = 262_144


def cells(run):
    """{(policy, column): {question id: row}}, checked against the selected questions."""
    want = {(q["id"], q["column"]) for q in json.loads((run.parent / "questions.json").read_text())}
    out = defaultdict(dict)
    for f in sorted((run / "recall").glob("*.json")):
        for r in json.loads(f.read_text()):
            cell = out[r["policy"], r["column"]]
            if r["id"] in cell:
                raise ValueError(f"{r['id']} twice")
            cell[r["id"]] = r
    for p in ROWS:
        if {(i, c) for c in COLUMNS for i in out[p, c]} != want:
            raise ValueError(f"{p}: questions missing or extra")
    for r in json.loads((run / "blind.json").read_text()):
        for c in (("now", "later") if r["column"] == "now" else ("recent",)):
            out["none", c][r["id"]] = r
    return out


def main(run):
    got = cells(run)
    for c in COLUMNS:
        rows = got["all", c]
        print(f"\n## {c}: {len(rows)} questions, {len({r['video'] for r in rows.values()})} videos")
        for p in (*ROWS, "none"):
            cell = got[p, c].values()
            size = [r["tokens"] for r in cell if "tokens" in r]
            print(f"{p:8} {100 * mean(r['score'] for r in cell):5.1f}",
                  f"tokens up to {max(size):,}, {sum(s > WINDOW for s in size)} past the native window" if size else "")
    gap = lambda a, b: interval([(r["video"], r["score"] - got[b][i]["score"]) for i, r in got[a].items()])
    plans = {"full history - latest minute": [((p, c), ("minute", c)) for c in COLUMNS for p in ROWS[:2]],
             "44% dropped - every token": [(("drop44", c), ("all", c)) for c in COLUMNS],
             "25 minutes later - right away": [((p, "later"), (p, "now")) for p in ROWS],
             "against no visual input": [((p, c), ("none", c)) for c in COLUMNS for p in ROWS]}
    for title, pairs in plans.items():
        print("\n##", title)
        for a, b in pairs:
            print(f"  {a} - {b}:", gap(a, b))
    # Added after the run: is the loss on recent questions only from exceeding the native window?
    inside = [i for i, r in got["drop44", "recent"].items() if r["tokens"] <= WINDOW]
    print(f"\n## recent questions where 44% dropped stays in the native window: {len(inside)}")
    print("  ", *(f"{p} {100 * mean(got[p, 'recent'][i]['score'] for i in inside):.1f}" for p in (*ROWS, "none")),
          "| 44% dropped - latest minute:", interval([(got["drop44", "recent"][i]["video"],
          got["drop44", "recent"][i]["score"] - got["minute", "recent"][i]["score"]) for i in inside]))
    print("\n## by type of video, 25 minutes later")
    kinds = defaultdict(list)
    for i, r in got["all", "later"].items():
        kinds[r["kind"]].append(i)
    for k, ids in sorted(kinds.items()):
        print(f"  {k:12} {len(ids):4}", *(f"{p} {100 * mean(got[p, 'later'][i]['score'] for i in ids):.1f}" for p in (*ROWS, "none")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
