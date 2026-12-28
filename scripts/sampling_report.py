"""python3 scripts/sampling_report.py <results folder> <token budget folder>

The second folder holds the token budget runs, one folder each. Joins the new accuracy rows to the saved ones question by question.
"""
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import interval
from scripts.token_budgets_report import OLD

SAVED = {"keep220": "every token", "keep124": "drop44-s0", "keep55": "drop75"}


def saved(folder):
    out = {}
    for f in folder.glob("*/*/[0-9]*.json"):
        for name, run in json.loads(f.read_text())["runs"].items():
            name = OLD.get(name, name)
            if name in SAVED:
                out.setdefault(SAVED[name], {}).update({a[0]: a[4] for a in run["answers"]})
    if any(len(v) != 1151 for v in out.values()) or len(out) != len(SAVED):
        raise ValueError({k: len(v) for k, v in out.items()})
    return out


def accuracy(folder, earlier, expect=1151):
    files = [json.loads(f.read_text()) for f in sorted(folder.glob("[0-9]*.json"))]
    asked = {q["id"]: q for f in files for q in f["questions"]}
    score = {k: v for k, v in earlier.items()}
    tokens = {}
    for name in files[0]["runs"]:
        score[name] = {r["id"]: r["score"] for f in files for r in f["runs"][name]}
        tokens[name] = {r["id"]: r["tokens"] for f in files for r in f["runs"][name]}
    n = sum(len(f["questions"]) for f in files)
    if len(asked) != expect or n != expect or any(set(v) != set(asked) for v in score.values()):
        raise ValueError(f"coverage: {n} rows")
    score["drop44 mean of 3 seeds"] = {i: mean(score[f"drop44-s{s}"][i] for s in range(3)) for i in asked}
    kinds = {"all": lambda q: True, "current scene": lambda q: q["kind"] == "current",
             "earlier event": lambda q: q["kind"] == "recall",
             "reading text": lambda q: "ext" in q["task"] and ("ecog" in q["task"] or "Rich" in q["task"]),
             "spatial": lambda q: q["task"] == "Spatial understanding",
             "over 5 min": lambda q: q["time"] > 300}
    out = {}
    for kind, pick in kinds.items():
        ids = [i for i, q in asked.items() if pick(q)]
        against = lambda a, b: interval([(asked[i]["video"], score[a][i] - score[b][i]) for i in ids])
        out[kind] = dict(questions=len(ids),
                         score={k: round(100 * mean(v[i] for i in ids), 2) for k, v in score.items()},
                         minus_every_token={k: against(k, "every token") for k in score if k != "every token"},
                         minus_drop44={k: against(k, "drop44 mean of 3 seeds")
                                       for k in ("480x256", "1fps", "1fps+newest")})
    out["median tokens"] = {k: median(v.values()) for k, v in tokens.items()}
    out["tasks"] = sorted({q["task"] for q in asked.values()})
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, v in accuracy(root / "accuracy", saved(Path(sys.argv[2]))).items():
        print(k, json.dumps(v))
