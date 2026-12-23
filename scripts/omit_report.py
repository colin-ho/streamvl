"""Aggregate the paired pilot, resampling videos rather than individual choices."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

MODES = ("fresh", "reuse", "omit", "random")


def aggregate(rows):
    videos = defaultdict(dict)
    for r in rows:
        v = videos[r["video"]]
        if r["mode"] in v:
            raise ValueError("duplicate run")
        v[r["mode"]] = r
    if len(videos) != 8 or any(set(v) != set(MODES) for v in videos.values()):
        raise ValueError("incomplete pilot")
    ids = set()
    for v in videos.values():
        base = v["fresh"]
        qs = [a["id"] for a in base["answers"]]
        if ids.intersection(qs) or len(set(qs)) != len(qs):
            raise ValueError("duplicate question")
        ids.update(qs)
        if base["visual"] != v["reuse"]["visual"] or v["omit"]["visual"] != v["random"]["visual"]:
            raise ValueError("unmatched visual budgets")
        for name, r in v.items():
            if [a["id"] for a in r["answers"]] != qs or r["groups"] != base["groups"]:
                raise ValueError("unpaired video")
            for i, a in enumerate(r["answers"]):
                ref = base["answers"][i]
                peer = v["reuse" if name in ("fresh", "reuse") else "random"]["answers"][i]
                if a["position"] != ref["position"] or a["length"] != peer["length"]:
                    raise ValueError("position or cache length mismatch")
            if base["answers"][-1]["length"] - r["answers"][-1]["length"] != base["visual"] - r["visual"]:
                raise ValueError("physical length mismatch")
    out = dict(questions=len(ids), videos=len(videos))
    for mode in MODES:
        runs = [v[mode] for v in videos.values()]
        answers = [a for r in runs for a in r["answers"]]
        stats = {k: sum(r[k] for r in runs) for k in ("visual","groups","seconds","prefill","kv")}
        stats["peak_gb"] = max(r["peak"] for r in runs)/1e9
        stats["accuracy"] = 100*mean(a["score"] for a in answers)
        stats["kv_mb_per_min"] = stats["kv"]*60/stats["groups"]/1e6
        for kind in ("current","recall"):
            scores = [a["score"] for a in answers if a["kind"] == kind]
            if scores:
                stats[kind] = [len(scores), 100*mean(scores)]
        out[mode] = stats

    def interval(values):
        values = sorted(values)
        return [values[500], values[19499]]

    rng = random.Random(0)
    draws = [rng.choices(list(videos), k=len(videos)) for _ in range(20000)]
    for control in ("fresh", "reuse", "random"):
        diffs = {}
        for name, v in videos.items():
            diff = [a["score"] - b["score"] for a,b in zip(
                v["omit"]["answers"], v[control]["answers"], strict=True)]
            diffs[name] = (sum(diff), len(diff))
        out["omit_minus_"+control] = interval(
            100*sum(diffs[k][0] for k in pick)/sum(diffs[k][1] for k in pick) for pick in draws)
    for field in ("seconds","prefill"):
        out[field+"_speedup"] = out["fresh"][field]/out["omit"][field]
        out[field+"_interval"] = interval(
            sum(videos[k]["fresh"][field] for k in pick)/sum(videos[k]["omit"][field] for k in pick)
            for pick in draws)
    return out


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    print(json.dumps(aggregate(rows), indent=2))
