"""Test the pre-registered token reuse claims on the independent questions. No GPU."""
import argparse
import gzip
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.prefill_chunks import check_size
from scripts.token_reuse import HOLD, cosine_name, random_name
from scripts.token_reuse_report import MARGIN, SCRIPT, STYLE, Plot, fmt, legend, quantile, survival, table

BASE, C90, C80, RANDOM = "baseline", cosine_name(.9), cosine_name(.8), random_name(.8, 0)
POLICIES = (C90, C80, RANDOM, HOLD)
PAIRS = ((C90, BASE), (C80, BASE), (RANDOM, BASE), (HOLD, BASE), (C80, RANDOM), (C80, HOLD), (C90, HOLD))


def lines(file):
    with (gzip.open(file, "rt") if file.suffix == ".gz" else file.open()) as f:
        yield from map(json.loads, f)


def load(files, baselines):
    size = None
    answers, streams = defaultdict(dict), defaultdict(list)
    for r in (r for file in baselines for r in lines(file)):
        if r["strategy"] == "2 fps":
            size = check_size(r, size)
            answers[BASE][r["id"]] = r
    for r in (r for file in files for r in lines(file)):
        if r["policy"] in POLICIES:
            size = check_size(r, size)
            if r["type"] == "stream":
                streams[r["policy"]].append(r)
            else:
                answers[r["policy"]][r["id"]] = r
    for policy in POLICIES:
        if set(answers[policy]) != set(answers[BASE]):
            raise ValueError(f"{policy} covers {len(answers[policy])} of {len(answers[BASE])} questions")
    for rows in answers.values():
        for r in rows.values():
            n, logits = len(r["right"]), np.array(r["letter_logits"])
            p = np.exp(logits - logits.max(1, keepdims=True))
            where = [(n - i) % n for i in range(n)]
            r["p_right"] = float(np.mean((p / p.sum(1, keepdims=True))[range(n), where]))
            r["choice"] = logits.argmax(1).tolist()
            assert [c == w for c, w in zip(r["choice"], where)] == r["right"]
    return answers, streams


def interval(answers, a, b=None, keep=lambda r: True, key="score", draws=20000):
    """Mean of a - b (or a) in points, 95% bootstrap interval over videos."""
    videos = defaultdict(list)
    for i, r in answers[BASE].items():
        if keep(r):
            videos[r["source"], r["video"]].append(
                100 * (answers[a][i][key] - (answers[b][i][key] if b else 0)))
    if not videos:
        return None
    total, count = (np.array([f(v) for v in videos.values()]) for f in (sum, len))
    pick = np.random.default_rng(0).integers(len(total), size=(draws, len(total)))
    low, high = np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])
    return dict(mean=float(total.sum() / count.sum()), low=float(low), high=float(high),
                n=int(count.sum()), videos=len(videos))


def summarize(answers, streams):
    every = answers[BASE].values()
    groups = {"all": lambda r: True}
    for source in sorted({r["source"] for r in every}):
        groups[source] = lambda r, s=source: r["source"] == s
    for kind in ("current", "recall"):
        groups[kind] = lambda r, k=kind: r["kind"] == k
    for (source, task), n in Counter((r["source"], r["task"]) for r in every).most_common():
        if n >= 30:
            groups[f"{source}: {task}"] = lambda r, s=source, t=task: (r["source"], r["task"]) == (s, t)
    out = {"groups": {}, "policies": {}}
    for name, keep in groups.items():
        out["groups"][name] = dict(
            accuracy={p: interval(answers, p, keep=keep) for p in (BASE, *POLICIES)},
            difference={f"{a} - {b}": interval(answers, a, b, keep) for a, b in PAIRS})
    out["p_right"] = {f"{a} - {b}": interval(answers, a, b, key="p_right") for a, b in PAIRS}
    for p in POLICIES:
        flat = streams[p]
        n = sum(v["groups"] for v in flat)
        add = lambda key: sum((Counter({int(a): c for a, c in v[key].items()}) for v in flat), Counter())
        runs, diff = add("runs_ended") + add("runs_cut"), [
            answers[p][i]["score"] - r["score"] for i, r in answers[BASE].items()]
        choices = [a != b for i, r in answers[BASE].items() for a, b in zip(answers[p][i]["choice"], r["choice"])]
        by_video = [sum(v["reused_per_group"]) / 220 / v["groups"] for v in flat]
        out["policies"][p] = dict(
            groups=n, reused=sum(sum(v["reused_per_group"]) for v in flat) / 220 / n,
            reused_by_video=dict(min=min(by_video), median=float(np.median(by_video)), max=max(by_video)),
            sent_bytes_per_second=sum(v["sent"] for v in flat) / n,
            relative_l2=sum(sum(v["relative_l2"]) for v in flat) / n, age_at_least=survival(add("ages")),
            stale_run=dict(median=quantile(runs, .5), p95=quantile(runs, .95), longest=max(runs)),
            choices_changed=float(np.mean(choices)),
            questions=dict(better=sum(d > 1e-9 for d in diff), worse=sum(d < -1e-9 for d in diff)))
    d = out["groups"]["all"]["difference"]
    out["tests"] = {
        "loss under 2 points, cosine 0.90": d[f"{C90} - {BASE}"]["low"] > MARGIN,
        "loss under 2 points, cosine 0.80": d[f"{C80} - {BASE}"]["low"] > MARGIN,
        "cosine 0.80 beats random": d[f"{C80} - {RANDOM}"]["low"] > 0,
        "cosine 0.80 beats every 2nd group": d[f"{C80} - {HOLD}"]["low"] > 0}
    return out


def forest(S, pairs, names):
    """One row per group of questions, one mark per comparison."""
    rows = [(g, S["groups"][g]["difference"]) for g in names]
    ends = [v for _, d in rows for a, b, _ in pairs for v in (d[f"{a} - {b}"]["low"], d[f"{a} - {b}"]["high"])]
    low, high = 2 * int(np.floor(min(ends + [-3]) / 2)), 2 * int(np.ceil(max(ends + [3]) / 2))
    step, p = 2 if high - low <= 24 else 4, None
    Plot.H, Plot.L, Plot.R = 60 + 26 * len(rows) * max(1, len(pairs) * .6), 230, 20
    p = Plot((low, high), (0, 1), [(v, f"{v:+d}" if v else "0") for v in range(low, high + 1, step)], [],
             "Points, 95% interval over videos", "")
    at = lambda k: p.T + (k + .5) * (p.H - p.T - p.B) / len(rows)
    for v, cls in ((0, "ref"), (MARGIN, "grid")):
        p.parts.append(f'<line class="{cls}" x1="{p.px(v):.1f}" x2="{p.px(v):.1f}" y1="{p.T}" y2="{p.H-p.B}"/>')
    for k, (g, d) in enumerate(rows):
        n = S["groups"][g]["accuracy"][BASE]["n"]
        p.parts.append(f'<text x="{p.L-10}" y="{at(k)+4:.1f}" text-anchor="end">{html.escape(g)} ({n})</text>')
        for j, (a, b, cls) in enumerate(pairs):
            x, y = d[f"{a} - {b}"], at(k) + (j - (len(pairs) - 1) / 2) * 13
            p.parts.append(
                f'<line class="whisker {cls}" x1="{p.px(x["low"]):.1f}" x2="{p.px(x["high"]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                f'<g class="mark" tabindex="0" data-tip="{fmt(x)}|{html.escape(g)}|{a} minus {b}">'
                f'<circle class="dot {cls}" cx="{p.px(x["mean"]):.1f}" cy="{y:.1f}" r="5"/>'
                f'<circle class="hit" cx="{p.px(x["mean"]):.1f}" cy="{y:.1f}" r="12"/></g>')
    return p.svg("Accuracy differences by group of questions")


def report(S, text):
    main = [g for g in S["groups"] if ":" not in g]
    G = S["groups"]
    accuracy = table(["Questions", "n", *(p.replace(" seed 0", "") for p in (BASE, *POLICIES))],
                     [[g, G[g]["accuracy"][BASE]["n"],
                       *(f"{G[g]['accuracy'][p]['mean']:.1f}%" for p in (BASE, *POLICIES))] for g in G])
    cost = table(["Policy", "Tokens reused", "MB per second", "Relative L2", "Choices changed", "Better / worse",
                  "Median, 95th, longest stale stretch"],
                 [[p, f"{s['reused']:.1%}", f"{s['sent_bytes_per_second']/1e6:.3f}", f"{s['relative_l2']:.2f}",
                   f"{s['choices_changed']:.1%}", f"{s['questions']['better']} / {s['questions']['worse']}",
                   "{median} / {p95} / {longest} s".format(**s["stale_run"])] for p, s in S["policies"].items()])
    base = [(C90, BASE, "s3"), (C80, BASE, "s1"), (RANDOM, BASE, "s2"), (HOLD, BASE, "ink")]
    rivals = [(C80, RANDOM, "s2"), (C80, HOLD, "ink")]
    diffs = table(["Difference, all questions", "Accuracy", "Probability of right option"],
                  [[k, fmt(v), fmt(S["p_right"][k])] for k, v in G["all"]["difference"].items()])
    body = f"""<h1>{text['title']}</h1>{text['lead']}
<h2>Loss against the full baseline</h2>{legend(("s3", "Cosine 0.90"), ("s1", "Cosine 0.80"), ("s2", "Random, matched to 0.80"), ("ink", "Every 2nd group"))}
{forest(S, base, main)}<p class="note">Left of zero is worse than baseline. The thin line marks the 2-point margin.</p>
<h2>Does choosing by cosine beat the simple controls?</h2>{legend(("s2", "Cosine 0.80 minus random"), ("ink", "Cosine 0.80 minus every 2nd group"))}
{forest(S, rivals, main)}<p class="note">Right of zero favours cosine.</p>{diffs}
<h2>By task</h2><p>Exploratory. Tasks with at least 30 questions.</p>{forest(S, rivals, [g for g in G if ":" in g])}
<h2>Accuracy</h2>{accuracy}<h2>Reuse, bytes and staleness</h2>{cost}{text['end']}"""
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{text["title"]}</title><style>{STYLE}.whisker.s3{{stroke:var(--s3)}}.whisker.ink{{stroke:var(--ink)}}</style><body>{body}<div id="tip"></div><script>{SCRIPT}</script></html>')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--baseline", type=Path, nargs="+", required=True, help="recorded 2 fps rows")
    p.add_argument("--text", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    S = summarize(*load(a.files, a.baseline))
    text = json.loads(a.text.read_text()) if a.text else dict(title="Token reuse confirmation", lead="", end="")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "confirm-summary.json").write_text(json.dumps(S, indent=1) + "\n")
    (a.out / "confirm-report.html").write_text(report(S, text))
    for g, v in S["groups"].items():
        print(f"{g:<34}{v['accuracy'][BASE]['n']:>5} " + " ".join(f"{x['mean']:5.1f}" for x in v["accuracy"].values())
              + "  | " + " | ".join(fmt(x) for x in v["difference"].values()))
    print("p_right", {k: fmt(v) for k, v in S["p_right"].items()})
    print(json.dumps(S["policies"], indent=0).replace("\n", " "))
    print(json.dumps(S["tests"], indent=1))


if __name__ == "__main__":
    main()
