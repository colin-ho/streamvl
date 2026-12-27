"""python3 scripts/recall_report.py <results folder> <blind.json>

Scores per cell, and the comparisons planned before the run, with video bootstrap intervals.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.limits_report import interval

COLUMNS = ("now", "after", "600", "1500")
ROWS = ("all", "drop44", "1fps+newest", "minute")


def cells(folder, expect=203):
    out, tokens = defaultdict(dict), defaultdict(list)
    for f in sorted(folder.glob("[0-9]*.json")):
        _, name, column = f.stem.split("-", 1)[0], *f.stem.split("-", 1)[1].rsplit("-", 1)
        for r in json.loads(f.read_text()):
            if r["id"] in out[name, column]:
                raise ValueError(f"{r['id']} twice in {name} {column}")
            out[name, column][r["id"]] = r
            tokens[name, column].append(r["tokens"])
    want = {(n, c) for n in ROWS for c in COLUMNS}
    ids = [set(v) for v in out.values()]
    if set(out) != want or any(i != ids[0] for i in ids) or len(ids[0]) != expect:
        raise ValueError({k: len(v) for k, v in out.items()})
    return out, {k: max(v) for k, v in tokens.items()}


def main(folder, blind):
    got, tokens = cells(folder)
    got["none", "none"] = {r["id"]: r for r in json.loads(blind.read_text())}
    info = got["all", "now"]
    score = {k: {i: r["score"] for i, r in v.items()} for k, v in got.items()}
    sets = {"all": list(info)}
    for i, r in info.items():
        sets.setdefault(r["task"] if i.startswith("ovo") else "StreamingBench", []).append(i)
    # Questions the model gets right with the video in front of it and wrong without any video.
    sets["needs the video"] = [i for i in info if score["all", "now"][i] == 1 and score["none", "none"][i] < .5]
    for name, ids in sets.items():
        print(f"\n## {name}: {len(ids)} questions, {len({info[i]['video'] for i in ids})} videos,",
              f"no video {100 * mean(score['none', 'none'][i] for i in ids):.1f}")
        for row in ROWS:
            print(f"{row:12}", *(f"{100 * mean(score[row, c][i] for i in ids):6.1f}" for c in COLUMNS),
                  *([str([tokens[row, c] for c in COLUMNS])] if name == "all" else []))
    vs = lambda a, b, ids: interval([(info[i]["video"], score[a][i] - score[b][i]) for i in ids])
    plans = [("long history alone: after - now", *[((r, "after"), (r, "now")) for r in ROWS[:3]]),
             ("answer is old: 25 min later - after", *[((r, "1500"), (r, "after")) for r in ROWS[:3]]),
             ("25 min later - 10 min later", *[((r, "1500"), (r, "600")) for r in ROWS[:3]]),
             ("keep it all - latest minute, 25 min later", *[((r, "1500"), ("minute", "1500")) for r in ROWS[:3]]),
             ("keep it all - latest minute, 10 min later", *[((r, "600"), ("minute", "600")) for r in ROWS[:3]]),
             ("against no video, 25 min later", *[((r, "1500"), ("none", "none")) for r in ROWS]),
             ("half the tokens - every token", *[((r, c), ("all", c)) for r in ROWS[1:3] for c in COLUMNS]),
             ("1 fps + newest - 44% dropped", *[(("1fps+newest", c), ("drop44", c)) for c in COLUMNS])]
    for title, *pairs in plans:
        print("\n##", title)
        for a, b in pairs:
            print(f"  {a} - {b}:", vs(a, b, sets["all"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
