"""Video-clustered paired bootstrap for the full development suite."""
from statistics import mean
import numpy as np


def summarize(data,groups):
    methods=("fresh","cosine","random")
    rng=np.random.default_rng(0)
    n=len(data)
    # Shared draws across policies and timing quantities.
    idx=rng.integers(0,n,size=(20000,n),dtype=np.int32)
    def estimate(x,y):
        x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
        values=x[idx].sum(1)/y[idx].sum(1)
        lo,hi=np.percentile(values,[2.5,97.5])
        return [float(x.sum()/y.sum()),float(lo),float(hi)]
    if len({r["model"] for r in data})!=1:
        raise ValueError("model mismatch")
    out={"videos":n,"questions":sum(len(groups[r["video"]]) for r in data)}
    scores={}
    times={}
    prefill={}
    for method in methods:
        trials=[r["runs"][method] for r in data]
        scores[method]=np.array([100*sum(a[4] for a in t["answers"]) for t in trials])
        times[method]=[r["decode"]+r["vision"]+t["seconds"] for r,t in zip(data,trials)]
        prefill[method]=[r["select"]+r["append"] for r in trials]
        sub={}
        for key in ("sb101","ovo","current","recall"):
            values=[100*a[4] for row,t in zip(data,trials)
                    for q,a in zip(groups[row["video"]],t["answers"],strict=True)
                    if key in (q["source"],q["kind"])]
            sub[key]=[len(values),mean(values)] if values else None
        out[method]=dict(accuracy=estimate(scores[method],[len(r["answers"]) for r in trials]),
            visual=sum(sum(t["counts"]) for t in trials),calls=sum(len(r["calls"]) for r in trials),
            kv_bytes=sum(t["kv"] for t in trials),peak_gb=max(t["peak"] for t in trials)/1e9,
            prefill=sum(prefill[method]),estimated_total=sum(times[method]),subgroups=sub)
    for ctrl in ("fresh","random"):
        out["cosine_minus_"+ctrl]=estimate(scores["cosine"]-scores[ctrl],
            [len(groups[r["video"]]) for r in data])
    out["speedup"]=estimate(times["fresh"],times["cosine"])
    out["prefill_speedup"]=estimate(prefill["fresh"],prefill["cosine"])
    out["removed"]=1-out["cosine"]["visual"]/out["fresh"]["visual"]
    out["tests"]=dict(quality=out["cosine_minus_fresh"][1]>-2,
                      selection=out["cosine_minus_random"][1]>0,
                      reduction=out["removed"]>=.25,speed=out["speedup"][1]>1)
    return out
