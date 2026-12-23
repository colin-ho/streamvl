"""Check identical video workloads and compare predictions across SDPA paths."""
import json
from pathlib import Path
from statistics import median
import sys
if __package__:
    from .omit_report import aggregate, MODES
else:
    from omit_report import aggregate, MODES


def compare(rows):
    results = {}
    indexed = {}
    first = {}
    for backend in ("auto","flash"):
        records = [r for r in rows if r["backend"] == backend]
        results[backend] = aggregate(records)
        indexed[backend] = {(r["video"],r["mode"]):r for r in records}
        first[backend] = {}
        for r in records:
            if r["mode"] in ("omit","random"):
                first[backend].setdefault(r["video"], r)
    a,b = indexed.values()
    if a.keys()!=b.keys() or len(a)!=32 or len(rows)!=64:
        raise ValueError("unpaired video or mode")
    differences = {}
    for mode in MODES:
        flips,delta,changed = [],[],[]
        n=0
        for key,x in a.items():
            if key[1]!=mode:
                continue
            y=b[key]
            if any(x[f]!=y[f] for f in ("groups","linear","kv","visual","first_tokens")):
                raise ValueError("different workload")
            for u,v in zip(x["answers"],y["answers"],strict=True):
                if any(u[f]!=v[f] for f in ("id","kind","length","position")):
                    raise ValueError("different question or prefix")
                if u["score"]!=v["score"]:
                    changed.append([u["id"],u["score"],v["score"]])
                for j,(p,q) in enumerate(zip(u["logits"],v["logits"],strict=True)):
                    n+=1
                    if p.index(max(p))!=q.index(max(q)):
                        flips.append([u["id"],j])
                    delta.extend(abs(l-r) for l,r in zip(p,q,strict=True))
        differences[mode]=dict(choices=n, flips=flips, changed=changed, max_abs=max(delta))
    results["differences"]=differences
    seen={643}  # 101 warm-up runs through the same first chunk as video 101
    firsts=[]
    for video,x in first["auto"].items():
        y=first["flash"][video]
        if x["mode"]!=y["mode"]:
            raise ValueError("first sparse policy differs")
        size=x["first_tokens"]
        firsts.append(dict(video=video,tokens=size,novel=size not in seen,
                           auto=x["first_ms"],flash=y["first_ms"]))
        seen.add(size)
    results["firsts"]=firsts
    results["novel_medians"]={k:median(r[k] for r in firsts if r["novel"]) for k in ("auto","flash")}
    return results


if __name__=="__main__":
    with Path(sys.argv[1]).open() as f:
        print(json.dumps(compare([json.loads(l) for l in f]),indent=2))
