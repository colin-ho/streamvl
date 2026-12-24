"""Audit downloaded per-video records and summary using only the standard library."""
import argparse
import json
from math import isclose
from pathlib import Path
from omit_full import POLICIES, plan, verify


def audit(root,reference,revision):
    groups,parts=plan(reference)
    ids=set()
    summary=json.loads((root/"summary.json").read_text())
    rows=[]
    for j,videos in enumerate(parts):
        for i,v in enumerate(videos):
            row=json.loads((root/str(j)/f"{i:03}.json").read_text())
            verify(row,groups[v],revision)
            ids.update(q["id"] for q in groups[v])
            rows.append(row)
    if len(ids)!=1151 or len(rows)!=398 or summary["questions"]!=1151 or summary["videos"]!=398:
        raise ValueError("incomplete suite")
    for policy in POLICIES:
        trials=[r["runs"][policy] for r in rows]
        stats=summary[policy]
        answers=[a for r in trials for a in r["answers"]]
        if (len(answers)!=1151 or {a[0] for a in answers}!=ids or
                not isclose(100*sum(a[4] for a in answers)/1151,stats["accuracy"][0]) or
                sum(sum(t["counts"]) for t in trials)!=stats["visual"] or
                not isclose(sum(t["select"]+t["append"] for t in trials),stats["prefill"]) or
                not isclose(sum(r["decode"]+r["vision"]+r["runs"][policy]["seconds"]
                                for r in rows),stats["estimated_total"])):
            raise ValueError("inconsistent summary for "+policy)
    print("Verified 398 videos and 1151 distinct questions per policy")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--reference",type=Path,default=Path("results/confirmation-final-ovo4"))
    parser.add_argument("--revision",default="7e50a5db7f6b7ca4da1b831f54029589fa7bdb6f")
    args=parser.parse_args()
    audit(args.root,args.reference,args.revision)
