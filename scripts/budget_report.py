"""Validate budget trials, aggregate per video and bootstrap paired schedules."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean, median, pstdev
import sys
if __package__:
    from .budget import batches, configs
else:
    from budget import batches, configs


def validate(r, rule):
    counts = r["counts"]
    n = physical = visual = 0
    calls = iter(r["calls"])
    for _,stop,length,_,_,_ in r["answers"]:
        if not n <= stop <= len(counts):
            raise ValueError("question outside the stream")
        for ix in batches(n,counts[n:stop],**rule):
            call = next(calls,None)
            if call is None or call[:2] != [len(ix),sum(counts[ix.start:ix.stop])]:
                raise ValueError("wrong batch or question boundary")
            physical += call[2]
            visual += call[1]
        if physical != length or visual != sum(counts[:stop]):
            raise ValueError("wrong physical prefix")
        n=stop
    if n != len(counts) or next(calls,None) is not None:
        raise ValueError("incomplete schedule")


def analyze(data):
    videos,rows=data["videos"],data["rows"]
    if len(videos)!=8 or [v[0] for v in videos]!=list(range(8)):
        raise ValueError("missing video")
    common=[v[2]+v[3] for v in videos]
    spec={name:(omit,rule) for name,omit,rule in configs()}
    runs=defaultdict(dict)
    for r in rows:
        key=r["name"],r["j"]
        if r["rep"] in runs[key]:
            raise ValueError("duplicate trial")
        runs[key][r["rep"]]=r
        validate(r,spec[r["name"]][1])
    ids=[a[0] for i in range(8) for a in runs["fresh4",i][0]["answers"]]
    if len(ids)!=33 or len(set(ids))!=33 or len(rows)!=160:
        raise ValueError("wrong sample")
    out={}
    per={}
    for name,(omit,rule) in spec.items():
        timed=[]
        calls=[]
        scores=[]
        changes=total=unstable=0
        for i in range(8):
            by_rep=runs[name,i]
            repeat=name in {"fresh4","fresh16","omit4","omit16"} or name.startswith("budget")
            if set(by_rep) != ({0,1} if repeat else {0}):
                raise ValueError("missing repeat")
            r=by_rep[0]
            ref=runs["omit4" if omit else "fresh4",i][0]
            for trial in by_rep.values():
                if trial["counts"]!=ref["counts"] or trial["kv"]!=ref["kv"]:
                    raise ValueError("different workload")
                for a,b,d in zip(trial["answers"],ref["answers"],runs["fresh4",i][0]["answers"],strict=True):
                    if a[:4]!=b[:4] or a[0]!=d[0] or a[3]!=d[3]:
                        raise ValueError("different positions")
            for j,(a,b) in enumerate(zip(r["answers"],ref["answers"],strict=True)):
                scores.append(a[4])
                total+=len(a[5])
                changes+=sum(x!=y for x,y in zip(a[5],b[5],strict=True))
                if repeat:
                    unstable+=sum(x!=y for x,y in zip(a[5],by_rep[1]["answers"][j][5],strict=True))
            calls.extend(r["calls"])
            timed.append({k:mean(t[k] for t in by_rep.values()) for k in ("select","append","seconds")})
        per[name]=timed
        sizes=[c[1] for c in calls]
        prefill=sum(t["select"]+t["append"] for t in timed)
        out[name]=dict(calls=len(calls),visual=sum(sizes),mean=mean(sizes),median=median(sizes),
                      sd=pstdev(sizes),max_groups=max(c[0] for c in calls),prefill=prefill,
                      select=sum(t["select"] for t in timed),lm_pipeline=sum(t["seconds"] for t in timed),
                      estimated_total=sum(common)+sum(t["seconds"] for t in timed),
                      peak_gb=max(t["peak"] for i in range(8) for t in runs[name,i].values())/1e9,
                      accuracy=100*mean(scores),changes=changes,choices=total,repeat_changes=unstable)
    rng=random.Random(0)
    draws=[rng.choices(range(8),k=8) for _ in range(10000)]
    def compare(a,b):
        x,y=per[a],per[b]
        ratios=sorted(sum(common[i]+x[i]["seconds"] for i in draw)/
                      sum(common[i]+y[i]["seconds"] for i in draw) for draw in draws)
        return [out[a]["estimated_total"]/out[b]["estimated_total"],ratios[250],ratios[9749],
                sum(u["seconds"]>v["seconds"] for u,v in zip(x,y))]
    pairs=[("omit4","budget880"),("fresh4","budget880"),("fresh16","omit16"),
           ("fresh16","budget3520"),("fresh4","fresh16"),("omit16","budget3520"),
           ("fresh16","budget1760"),("omit8","budget880")]
    return dict(common=sum(common),stats=out,comparisons={a+"/"+b:compare(a,b) for a,b in pairs})


if __name__=="__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())),indent=2))
