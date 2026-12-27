"""python3 scripts/compelling_report.py <results folder> <earlier omission-full folder>

Joins the new accuracy rows to the saved ones question by question.
"""
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.limits_report import interval

SAVED = {"fresh": "every token", "fixed": "drop44-s0", "keep55": "drop75"}


def saved(folder):
    out = {}
    for f in folder.glob("*/*/[0-9]*.json"):
        for name, run in json.loads(f.read_text())["runs"].items():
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


def history(folder, expect=222):
    runs = {}
    for f in sorted(folder.glob("[0-9]*.json")):
        d = json.loads(f.read_text())
        r = runs.setdefault((d["keep"], d["level"]), dict(rows={}, prefix=[], position=[]))
        r["rows"].update({x["id"]: x for x in d["rows"]})
        r["prefix"].append(d["prefix_tokens"])
        r["position"].append(max(x["position"] for x in d["rows"]))
    out = []
    for (keep, level), r in sorted(runs.items(), key=lambda x: (-x[0][0], x[0][1])):
        rows, base = r["rows"], runs[keep, 0]["rows"]
        if len(rows) != expect or set(rows) != set(base):
            raise ValueError((keep, level, len(rows)))
        diff = lambda other, pick=lambda x: True: interval(
            [(x["video"], x["score"] - other[i]["score"]) for i, x in rows.items() if pick(x)])
        out.append(dict(keep=keep, level=level, prefix=r["prefix"], most=max(x["tokens"] for x in rows.values()),
                        most_position=max(r["position"]),
                        score=round(100 * mean(x["score"] for x in rows.values()), 2),
                        minus_no_history=diff(base) if level else None,
                        current=round(100 * mean(x["score"] for x in rows.values() if x["kind"] == "current"), 2),
                        recall=round(100 * mean(x["score"] for x in rows.values() if x["kind"] == "recall"), 2),
                        minus_every_token=diff(runs[220, level]["rows"]) if keep != 220 else None,
                        changed=sum(x["chosen"] != base[i]["chosen"] for i, x in rows.items())))
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if (root / "history").is_dir():
        for r in history(root / "history"):
            print(json.dumps(r))
    if (root / "accuracy").is_dir():
        for k, v in accuracy(root / "accuracy", saved(Path(sys.argv[2]))).items():
            print(k, json.dumps(v))
