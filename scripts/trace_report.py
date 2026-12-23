"""Account for synchronized prefill time in the omission diagnostic."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys


def records(lines):
    pending = defaultdict(list)
    seen = set()
    for line in lines:
        if line.startswith("CHUNKS "):
            i,label,start,entries = json.loads(line[7:])
            key = i,label
            if start != len(pending[key]):
                raise ValueError("missing chunk or overlapping offsets")
            pending[key].extend(entries)
        elif line.startswith("TRACE {"):
            run = json.loads(line[6:])
            key = run["i"],run["label"]
            chunks = pending.pop(key, [])
            if len(chunks) != run["count"] or key in seen:
                raise ValueError("missing chunks or duplicate trial")
            seen.add(key)
            yield dict(run,chunks=chunks)
    if pending:
        raise ValueError("incomplete trial")


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["i"] in groups[r["label"]]:
            raise ValueError("duplicate trial")
        groups[r["label"]][r["i"]] = r
    indices = set(range(8))
    for label in ("dense","first","same","other","warm_fresh","warm_omit"):
        if set(groups[label]) != indices:
            raise ValueError("incomplete diagnostic")
    for i in indices:
        def schedule(label):
            return [(x["prefix"],x["tokens"]) for x in groups[label][i]["chunks"]]
        for label in ("same","other","warm_omit","evicted"):
            if i in groups.get(label, {}) and schedule(label) != schedule("first"):
                raise ValueError("mismatched sparse shapes")
        if schedule("dense") != schedule("warm_fresh"):
            raise ValueError("mismatched dense shapes")

    def aggregate(label, subset):
        trials = [groups[label][i] for i in sorted(subset)]
        chunks = [x for t in trials for x in t["chunks"]]
        by_kernel = Counter()
        for x in chunks:
            by_kernel.update(x["bench"])
        ms = sum(t["prefill"] for t in trials)*1000
        lm = sum(x["lm"] for x in chunks)
        pack = sum(x["pack"] for x in chunks)
        return dict(n=len(trials), calls=len(chunks), seconds=sum(t["wall"] for t in trials),
                    prefill_ms=ms, lm_ms=lm, pack_ms=pack, other_ms=ms-lm-pack,
                    tune_ms=sum(by_kernel.values()), kernels=dict(by_kernel),
                    tuned_calls=sum(bool(x["bench"]) for x in chunks),
                    exact=all(t["same_logits"] for t in trials),
                    scores=all(t["same_scores"] for t in trials))
    # cProfile adds Python overhead to both first and repeat on two videos.
    plain = {i for i,t in groups["first"].items() if t["profile"] is None}
    summary = {"plain": {k:aggregate(k, plain) for k in ("first","same","other")},
               "warm": {k:aggregate(k, indices) for k in ("warm_fresh","warm_omit")}}
    if "evicted" in groups:
        summary["eviction"] = {k:aggregate(k, groups["evicted"]) for k in ("first","same","evicted")}
    return summary


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        data = [json.loads(l) for l in f]
    print(json.dumps(summarize(data), indent=2))
