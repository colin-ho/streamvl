"""Compare answer letters at each option rotation and scores per question."""
from math import isfinite


def compare(control, batched, expected):
    def index(rows):
        data = {}
        for row in rows:
            if row["type"] == "answer":
                key = row["id"], row["policy"]
                if key in data:
                    raise ValueError("duplicate answer")
                data[key] = row
        if data.keys() != expected:
            raise ValueError("missing or unexpected answers")
        return data

    a, b = index(control), index(batched)
    n = changes = scores = 0
    diffs, changed = [], []
    for key, x in a.items():
        y = b[key]
        if x["groups"] != y["groups"]:
            raise ValueError("different histories")
        scores += x["score"] != y["score"]
        for i, (u, v) in enumerate(zip(x["letter_logits"], y["letter_logits"], strict=True)):
            if not all(map(isfinite, u+v)):
                raise ValueError("nonfinite logits")
            diffs.extend(abs(l-r) for l, r in zip(u, v, strict=True))
            n += 1
            if u.index(max(u)) != v.index(max(v)):
                changes += 1
                changed.append([*key, i, x["score"], y["score"]])
    return dict(answers=len(a), rotations=n, flips=changes, changed=changed,
                score_changes=scores, logits=len(diffs), abs_sum=sum(diffs),
                abs_max=max(diffs), score1=sum(x["score"] for x in a.values()),
                score4=sum(y["score"] for y in b.values()))
