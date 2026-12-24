"""Whole-video atomic checkpoints. The CPU stage and workers share validation."""
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.questions import questions, path
from scripts.streamingbench import pairs
from scripts.budget_report import validate
from scripts.ovo_shards import assign

REF = "c008e968008029e27af401e3c5d3703772aa5db7"
TARGET = 3520
POLICIES = ("fresh", "cosine", "random")
ORDERS = list(permutations(POLICIES))


def plan(ref):
    rows = []
    for source,n in (("sb101",198),("ovo",953)):
        with (ref/f"baseline-{source}.jsonl").open() as f:
            sample = list(map(json.loads,f))
        if len(sample)!=n or any(r["source"]!=source or r["commit"]!=REF or
                                  r["strategy"]!="2 fps" for r in sample):
            raise ValueError("incompatible reference")
        rows.extend(sample)
    if len({r["id"] for r in rows})!=1151:
        raise ValueError("duplicate question")
    parts, costs = assign(rows)
    if sum(map(len,parts))!=398 or sum(costs)!=108734:
        raise ValueError("unexpected coverage")
    groups=defaultdict(list)
    for r in rows:
        groups[r["video"]].append(r)
    for qs in groups.values():
        qs.sort(key=lambda q:q["time"])
    for videos in parts:
        videos.insert(0,videos.pop())  # verify a short video before the longest one
    return groups,parts


def verify(row,qs,revision):
    if (row["revision"]!=revision or row["video"]!=qs[0]["video"] or
        row["target"]!=TARGET or set(row["runs"])!=set(POLICIES)):
        raise ValueError("incompatible result")
    runs=row["runs"]
    for name,r in runs.items():
        validate(r,dict(target=TARGET))
        if (r["name"]!=name or r["counts"][0]!=220 or
                any(not 0<=c<=220 for c in r["counts"]) or
                (name=="fresh" and min(r["counts"])!=220)):
            raise ValueError("invalid visual counts")
        for a,b,q in zip(r["answers"],runs["fresh"]["answers"],qs,strict=True):
            ident,stop,length,pos,score,choices=a
            n=q["options"]
            if (ident!=q["id"] or stop!=q["pair_count"] or pos!=b[3] or
                b[2]-length!=220*stop-sum(r["counts"][:stop]) or
                len(choices)!=n or any(c not in range(n) for c in choices) or
                score!=sum(c==(-j)%n for j,c in enumerate(choices))/n):
                raise ValueError(f"bad answer or prefix {ident}")
    if any(runs["cosine"][k]!=runs["random"][k] for k in ("counts","kv")):
        raise ValueError("unmatched random control")


def save(file,row):
    tmp=file.with_suffix(".part")
    tmp.write_text(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(file)


def worker(root,revision,index,groups,parts):
    import torch
    from budget_sweep import encode,trial,Engine,Scorer
    from streamvl.engine import REVISION
    from time import monotonic
    name=torch.cuda.get_device_name()
    print("DEVICE",name,torch.__version__,flush=True)
    if "H100" not in name:
        raise RuntimeError("unexpected GPU")
    engine=Engine()
    scorer=Scorer(engine)
    items=defaultdict(list)
    for q in questions("sb101")+questions("ovo"):
        items[q["video"]].append(q)
    for v in items:
        items[v].sort(key=lambda q:q["time"])
    folder=root/str(index)
    folder.mkdir(exist_ok=True,parents=True)
    def evaluate(qs,order):
        features,grid,decode,vision=encode(engine,qs)
        runs={}
        for policy in order:
            cfg=(policy,policy!="fresh",dict(target=TARGET))
            runs[policy]=trial(engine,scorer,qs,features,grid,cfg)
        return dict(video=qs[0]["video"],revision=revision,model=REVISION,device=name,
                    target=TARGET,decode=decode,vision=vision,runs=runs)
    with torch.inference_mode():
        verify(evaluate(items["101"][:1],POLICIES),groups["101"][:1],revision)
        print("WARM verified",flush=True)
        start=monotonic()
        for i,v in enumerate(parts[index]):
            file=folder/f"{i:03}.json"
            if file.exists():
                row=json.loads(file.read_text())
                verify(row,groups[v],revision)
                if row["model"]!=REVISION or row["device"]!=name:
                    raise ValueError("incompatible checkpoint")
            else:
                row=evaluate(items[v],ORDERS[(i+index)%6])
                verify(row,groups[v],revision)
                save(file,row)
            print(f"VIDEO {i+1}/{len(parts[index])} {(monotonic()-start)/60:.1f} min "
                  f"peak {max(r['peak'] for r in row['runs'].values())/1e9:.1f} GB",flush=True)


def main():
    stage,folder,revision,*rest=sys.argv[1:]
    root=Path(folder)
    groups,parts=plan(Path("/cache/results")/REF)
    if stage=="layout":
        qs=questions("sb101")+questions("ovo")
        expected={(r["video"],r["id"],r["time"],r["pair_count"]) for g in groups.values() for r in g}
        if len(qs)!=1151 or {(q["video"],q["id"],q["time"],pairs(q["time"],2)) for q in qs}!=expected:
            raise ValueError("annotation drift")
        if not all(path(q).is_file() for q in qs):
            raise ValueError("missing videos")
        root.mkdir(parents=True,exist_ok=True)
        print("LAYOUT",list(map(len,parts)),flush=True)
    elif stage=="worker":
        worker(root,revision,int(rest[0]),groups,parts)
    elif stage=="merge":
        from omission_report import summarize
        data=[]
        for j,videos in enumerate(parts):
            for i,v in enumerate(videos):
                row=json.loads((root/str(j)/f"{i:03}.json").read_text())
                verify(row,groups[v],revision)
                data.append(row)
        save(root/"summary.json",summarize(data,groups))
        print("VERIFIED 398 videos 1151 questions per method",flush=True)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    main()
