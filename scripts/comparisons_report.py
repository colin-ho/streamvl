"""python3 scripts/comparisons_report.py <LVBench run folder>

Sixty-pair states against the full history. Comparisons were fixed before the full run.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.limits_report import interval
from scripts.lvbench_report import COLUMNS, cells

NEW = ("spread", "mix")


def main(run):
    got, again = cells(run), defaultdict(dict)
    want = {(i, c) for c in COLUMNS for i in got["all", c]}
    for f in sorted((run / "sparse").glob("*.json")):
        for r in json.loads(f.read_text()):
            if r["id"] in again[r["policy"], r["column"]]:
                raise ValueError(f"{r['id']} twice")
            again[r["policy"], r["column"]][r["id"]] = r
    for p in ("minute", *NEW):
        if {(i, c) for c in COLUMNS for i in again[p, c]} != want:
            raise ValueError(f"{p}: questions missing or extra")
    pairs = [(got["minute", c][i], again["minute", c][i]) for i, c in want]
    print(f"latest minute, rerun: {sum(a['chosen'] == b['chosen'] for a, b in pairs)} of {len(pairs)} asks chose the same",
          f"in all orderings; mean score {100 * mean(a['score'] for a, _ in pairs):.2f} then {100 * mean(b['score'] for _, b in pairs):.2f}")
    for p in NEW:
        got.update({(p, c): again[p, c] for c in COLUMNS})
    for p in ("all", "drop44", "minute", *NEW, "none"):
        print(f"{p:8}", *(f"{c} {100 * mean(r['score'] for r in got[p, c].values()):5.1f}  " for c in COLUMNS),
              "" if p == "none" else f"tokens up to {max(r['tokens'] for c in COLUMNS for r in got[p, c].values()):,}")
    gap = lambda a, b, c, ids=None: interval([(r["video"], r["score"] - got[b, c][i]["score"])
                                              for i, r in got[a, c].items() if ids is None or i in ids])
    for a, b in (("all", "spread"), ("all", "mix"), ("drop44", "mix"), ("mix", "minute"), ("spread", "minute"), ("mix", "spread")):
        print(f"\n{a} - {b}:", *(f"{c} {gap(a, b, c)}" for c in COLUMNS))
    print("\n25 minutes later, by whether a sampled pair falls inside the evidence")
    for p in NEW:
        for name, test in (("hit", lambda n: n > 0), ("missed", lambda n: n == 0)):
            ids = {i for i, r in got[p, "later"].items() if test(r["covered"])}
            if ids:
                print(f"  {p} {name}: {len(ids)} questions,", *(f"{q} {100 * mean(got[q, 'later'][i]['score'] for i in ids):.1f}" for q in ("all", p, "minute", "none")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
