"""Summarize the limits runs: python3 scripts/limits_report.py <results folder>"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def interval(rows, draws=20000):
    """Mean of d, with a 95% interval from resampling whole videos. rows: (video, d)."""
    groups = defaultdict(list)
    for v, d in rows:
        groups[v].append(d)
    sums, rng = [(sum(g), len(g)) for g in groups.values()], random.Random(0)
    means = []
    for _ in range(draws):
        pick = rng.choices(sums, k=len(sums))
        means.append(sum(s for s, _ in pick) / sum(n for _, n in pick))
    means.sort()
    return [round(100 * x, 2) for x in (mean(d for _, d in rows), means[int(.025 * draws)], means[int(.975 * draws)])]


def files(folder):
    return [json.loads(f.read_text()) for f in sorted(folder.glob("[0-9]*.json"))]


def baseline(folder, expect=1151):
    rows = [r for f in files(folder) for r in f]
    if len(rows) != expect or len({r["id"] for r in rows}) != expect:
        raise ValueError(f"baseline: {len(rows)} rows")
    turns = [(a, b, x, y) for r in rows for a, b, x, y in zip(
        r["chosen"], r["cached"]["chosen"], r["right"], r["cached"]["right"], strict=True)]
    gap = [max(l) - sorted(l)[-2] for r in rows for l, a, b in zip(
        r["letter_logits"], r["chosen"], r["cached"]["chosen"]) if a != b]
    split = [r for r in rows if r["separate"]]
    best = lambda l: l.index(max(l))
    return dict(questions=len(rows), videos=len({r["video"] for r in rows}),
                separate_checked=len(split),
                separate_same_choice=sum(best(r["separate"]) == best(r["letter_logits"][0]) for r in split),
                separate_vs_cached_same=sum(best(r["separate"]) == best(r["cached"]["letter_logits"][0]) for r in split),
                shared_vs_cached_same=sum(best(r["letter_logits"][0]) == best(r["cached"]["letter_logits"][0]) for r in split),
                median_separate_gap=median(max(abs(a - b) for a, b in zip(r["separate"], r["letter_logits"][0])) for r in split),
                fresh=round(100 * mean(r["score"] for r in rows), 2),
                cached=round(100 * mean(r["cached"]["score"] for r in rows), 2),
                cached_minus_fresh=interval([(r["video"], r["cached"]["score"] - r["score"]) for r in rows]),
                requests=len(turns), different_choice=sum(a != b for a, b, _, _ in turns),
                cached_fixed=sum(y and not x for _, _, x, y in turns),
                cached_broke=sum(x and not y for _, _, x, y in turns),
                questions_with_a_change=sum(r["chosen"] != r["cached"]["chosen"] for r in rows),
                median_top_two_gap_when_changed=median(gap) if gap else None,
                gpu_minutes=round(sum(sum(r["ms"].values()) for r in rows) / 6e4, 1))


def heldout(folder, expect=None):
    data = files(folder)
    names = list(data[0]["runs"])
    rows = [(f["video"], q, {n: f["runs"][n][i] for n in names})
            for f in data for i, q in enumerate(f["questions"])]
    if expect and len(rows) != expect or len({q["id"] for _, q, _ in rows}) != len(rows):
        raise ValueError("heldout coverage")
    out = {}
    for part, keep in (("all", lambda q: True), ("ovo", lambda q: q["source"] == "ovo"),
                       ("streamingbench", lambda q: q["source"] != "ovo")):
        sub = [r for r in rows if keep(r[1])]
        out[part] = dict(questions=len(sub), videos=len({v for v, _, _ in sub}),
                         score={n: round(100 * mean(r[n]["score"] for _, _, r in sub), 2) for n in names},
                         minus_all={n: interval([(v, r[n]["score"] - r["all"]["score"]) for v, _, r in sub])
                                    for n in names[1:]})
        out[part]["minus_all"]["drop25 mean of seeds"] = interval(
            [(v, mean(r[f"drop25-s{s}"]["score"] for s in range(3)) - r["all"]["score"]) for v, _, r in sub])
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name, job in (("baseline", baseline), ("heldout", heldout)):
        if (root / name).is_dir():
            print(name, json.dumps(job(root / name), indent=1))
    for f in sorted((root / "streams").glob("[0-9]*.json")):
        r = json.loads(f.read_text())
        print({k: v for k, v in r.items() if k not in ("events", "answer_tokens")},
              "answer tokens", median(r["answer_tokens"]) if r["answer_tokens"] else "-")
