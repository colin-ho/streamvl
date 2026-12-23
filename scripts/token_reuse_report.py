"""Turn token reuse results into summary.json and a self-contained report.html. No GPU."""
import argparse
import html
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.prefill_chunks import check_size
from scripts.token_reuse import FIRST, OFF, SEEDS, THRESHOLDS, cosine_name, random_name

MARGIN = -2.0
mean_random = "random {:.2f}, mean of seeds".format


def load(files):
    size = None
    answers, streams = defaultdict(dict), defaultdict(dict)
    for file in files:
        for line in file.open():
            r = json.loads(line)
            size = check_size(r, size)
            if r["type"] == "stream":
                streams[r["policy"]][r["video"]] = r
                continue
            n = len(r["right"])
            logits = np.array(r["letter_logits"])
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            where = [(n - i) % n for i in range(n)]  # the right option moves one letter per rotation
            r["choice"] = logits.argmax(1).tolist()
            assert [c == w for c, w in zip(r["choice"], where)] == r["right"]
            r["p_right"] = float(np.mean(p[range(n), where]))
            answers[r["policy"]][r["id"]] = r
    ids = set(answers[OFF])
    if any(set(a) != ids for a in answers.values()):
        raise ValueError("policies cover different questions")
    for policy, rows in answers.items():
        for i, r in rows.items():
            r["changed"] = float(np.mean([a != b for a, b in zip(r["choice"], answers[OFF][i]["choice"])]))
    for t in THRESHOLDS:
        seeds = [answers[random_name(t, s)] for s in SEEDS]
        answers[mean_random(t)] = {i: {**seeds[0][i], **{
            k: float(np.mean([s[i][k] for s in seeds])) for k in ("score", "p_right", "changed")}} for i in answers[OFF]}
    return answers, streams


def interval(a, b, key="score", kind=None, draws=10000):
    """Mean of a - b (or of a) in points, with a 95% bootstrap interval over videos."""
    videos = defaultdict(list)
    for i, r in a.items():
        if kind in (None, r["kind"]):
            videos[r["video"]].append(100 * (r[key] - (b[i][key] if b else 0)))
    total = np.array([sum(v) for v in videos.values()])
    count = np.array([len(v) for v in videos.values()])
    pick = np.random.default_rng(0).integers(len(total), size=(draws, len(total)))
    low, high = np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])
    return dict(mean=float(total.sum() / count.sum()), low=float(low), high=float(high), n=int(count.sum()))


def verdict(d):
    return ("loss beyond 2 points ruled out" if d["low"] > MARGIN else
            "worse than baseline" if d["high"] < 0 else "inconclusive")


def survival(ages):
    """Share of delivered tokens at least this many groups old."""
    total = sum(ages.values())
    marks = [1, 2, 3, 5, 10, 20, 30, 60, 120, 200]
    return {m: sum(c for a, c in ages.items() if a >= m) / total for m in marks}


def quantile(counter, q):
    need, seen = q * sum(counter.values()), 0
    for value in sorted(counter):
        seen += counter[value]
        if seen >= need:
            return value
    return 0


def summarize(answers, streams):
    out = {}
    base = answers[OFF]
    names = [OFF, *(n for t in THRESHOLDS for n in (cosine_name(t), mean_random(t))), FIRST]
    for name in names:
        rows = answers[name]
        t = float(name.split()[1].strip(",")) if name[:6] in ("cosine", "random") else None
        # Sums over seeds, then ratios, so a mean-of-seeds row is comparable with a single policy.
        parts = ([streams[random_name(t, s)] for s in SEEDS] if name.startswith("random")
                 else [streams[name]])
        flat = [v for p in parts for v in p.values()]
        groups = sum(v["groups"] for v in flat)
        add = lambda key: sum((Counter({int(a): c for a, c in v[key].items()}) for v in flat), Counter())
        ages, ended, cut = add("ages"), add("runs_ended"), add("runs_cut")
        by_video = [sum(v["reused_per_group"]) / 220 / v["groups"] for v in flat]
        s = dict(
            accuracy=interval(rows, None), current=interval(rows, None, kind="current"),
            recall=interval(rows, None, kind="recall"), p_right=interval(rows, None, "p_right"),
            choices_changed=interval(rows, None, "changed"),
            reused=sum(sum(v["reused_per_group"]) for v in flat) / 220 / groups,
            reused_by_video=dict(min=min(by_video), median=float(np.median(by_video)), max=max(by_video)),
            sent_bytes_per_second=sum(v["sent"] for v in flat) / groups,
            sent_share=sum(v["sent"] for v in flat) / sum(v["raw"] for v in flat),
            relative_l2=sum(sum(v["relative_l2"]) for v in flat) / groups,
            cosine=sum(sum(v["cosine"]) for v in flat) / groups,
            worst_cosine=min(v["worst_cosine"] for v in flat),
            age_at_least=survival(ages),
            stale_run=dict(count=sum(ended.values()) + sum(cut.values()),
                           median=quantile(ended + cut, .5), p95=quantile(ended + cut, .95),
                           longest=max(ended + cut, default=0), still_stale_at_end=sum(cut.values())),
            position_longest_stale=np.mean([v["position_max_age"] for v in flat], 0).round(2).tolist())
        if name != OFF:
            s["vs_baseline"] = {k: interval(rows, base, kind=None if k == "all" else k)
                                for k in ("all", "current", "recall")}
            s["vs_baseline"]["p_right"] = interval(rows, base, "p_right")
            diff = [rows[i]["score"] - base[i]["score"] for i in base]
            s["questions"] = dict(better=sum(d > 1e-9 for d in diff), worse=sum(d < -1e-9 for d in diff),
                                  same=sum(abs(d) <= 1e-9 for d in diff))
            s["verdict"] = verdict(s["vs_baseline"]["all"])
        if name.startswith("cosine"):
            s["vs_random"] = {k: interval(rows, answers[mean_random(t)], kind=None if k == "all" else k)
                              for k in ("all", "current", "recall")}
            s["vs_random"]["p_right"] = interval(rows, answers[mean_random(t)], "p_right")
        if name.startswith("random"):
            s["seed_accuracy"] = [interval(answers[random_name(t, x)], None)["mean"] for x in SEEDS]
        out[name] = s
    return out


# ---- charts, as plain SVG

class Plot:
    W, H, L, R, T, B = 720, 340, 56, 150, 16, 46

    def __init__(self, x, y, xticks, yticks, xlabel, ylabel):
        self.x0, self.x1, self.y0, self.y1 = *x, *y
        self.parts = []
        for v, text in yticks:
            self.parts.append(f'<line class="grid" x1="{self.L}" x2="{self.W-self.R}" y1="{self.py(v):.1f}" '
                              f'y2="{self.py(v):.1f}"/><text x="{self.L-8}" y="{self.py(v)+4:.1f}" '
                              f'text-anchor="end">{text}</text>')
        for v, text in xticks:
            self.parts.append(f'<text x="{self.px(v):.1f}" y="{self.H-self.B+18}" text-anchor="middle">{text}</text>')
        self.parts.append(f'<text x="{(self.L+self.W-self.R)/2}" y="{self.H-8}" text-anchor="middle">{xlabel}</text>'
                          f'<text x="14" y="{(self.T+self.H-self.B)/2}" text-anchor="middle" '
                          f'transform="rotate(-90 14 {(self.T+self.H-self.B)/2})">{ylabel}</text>')

    def px(self, v):
        return self.L + (v - self.x0) / (self.x1 - self.x0) * (self.W - self.L - self.R)

    def py(self, v):
        return self.H - self.B - (v - self.y0) / (self.y1 - self.y0) * (self.H - self.T - self.B)

    def line(self, points, cls):
        self.parts.append(f'<polyline class="line {cls}" points="'
                          + " ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in points) + '"/>')

    def whisker(self, x, low, high, cls):
        self.parts.append(f'<line class="whisker {cls}" x1="{self.px(x):.1f}" x2="{self.px(x):.1f}" '
                          f'y1="{self.py(low):.1f}" y2="{self.py(high):.1f}"/>')

    def dot(self, x, y, cls, tip):
        a = f'cx="{self.px(x):.1f}" cy="{self.py(y):.1f}"'
        self.parts.append(f'<g class="mark" tabindex="0" data-tip="{html.escape(tip)}">'
                          f'<circle class="dot {cls}" {a} r="5"/><circle class="hit" {a} r="13"/></g>')

    def reference(self, y, text):
        self.parts.append(f'<line class="ref" x1="{self.L}" x2="{self.W-self.R}" y1="{self.py(y):.1f}" '
                          f'y2="{self.py(y):.1f}"/><text x="{self.W-self.R+6}" y="{self.py(y)+4:.1f}">{text}</text>')

    def label(self, x, y, text, dx=0, dy=-12, anchor="middle"):
        self.parts.append(f'<text class="strong" x="{self.px(x)+dx:.1f}" y="{self.py(y)+dy:.1f}" '
                          f'text-anchor="{anchor}">{text}</text>')

    def svg(self, name):
        return (f'<svg viewBox="0 0 {self.W} {self.H}" role="img" aria-label="{html.escape(name)}">'
                + "".join(self.parts) + "</svg>")


def legend(*items):
    return '<p class="legend">' + "".join(f'<span><i class="{c}"></i>{t}</span>' for c, t in items) + "</p>"


fmt = lambda d: f"{d['mean']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f})"


def tip(name, s):
    text = (f"{s['accuracy']['mean']:.1f}% correct|{name}|{s['reused']:.0%} of tokens reused|"
            f"{s['sent_bytes_per_second']/1e6:.2f} MB per second of video")
    return text + (f"|{fmt(s['vs_baseline']['all'])} points vs baseline" if "vs_baseline" in s else "")


def frame_rates(file, answers):
    """Accuracy of plain lower frame rates on the same questions, from the earlier pilot."""
    short, scores = {"_".join(i.split("_")[-2:]): i for i in answers[OFF]}, defaultdict(dict)
    for r in map(json.loads, file.open()):
        if r.get("fps") in (.25, .5, 1) and "score" in r:
            i = short[r["id"]]
            scores[r["fps"]][i] = {**answers[OFF][i], "score": r["score"]}
    out = {}
    for fps, rows in sorted(scores.items()):
        assert set(rows) == set(answers[OFF])
        out[f"{fps:g} fps"] = dict(
            accuracy=interval(rows, None), sent_bytes_per_second=fps / 2 * 220 * 5120,
            vs_baseline=interval(rows, answers[OFF]),
            cosine_minus_this={f"{t:.2f}": interval(answers[cosine_name(t)], rows) for t in THRESHOLDS})
    return out


def accuracy_chart(S, value, x, xticks, xlabel, rates=None):
    lows = [s["accuracy"]["mean"] for s in S.values()]
    bottom = math.floor(min(lows) / 10) * 10
    p = Plot(x, (bottom, 100), xticks, [(v, f"{v}%") for v in range(bottom, 101, 10)], xlabel,
             "Questions correct")
    base = S[OFF]
    p.reference(base["accuracy"]["mean"], f"Baseline {base['accuracy']['mean']:.1f}%")
    for kind, cls, name_of in (("random", "s2", mean_random), ("cosine", "s1", cosine_name)):
        names = [OFF, *(name_of(t) for t in THRESHOLDS)]
        p.line([(value(S[n]), S[n]["accuracy"]["mean"]) for n in names], cls)
        for n in names[1:]:
            p.dot(value(S[n]), S[n]["accuracy"]["mean"], cls, tip(n, S[n]))
    if rates:
        points = [(r["sent_bytes_per_second"] / 1e6, r["accuracy"]["mean"], n) for n, r in rates.items()]
        p.line([q[:2] for q in points] + [(value(base), base["accuracy"]["mean"])], "soft")
        for x_, y_, n in points:
            p.dot(x_, y_, "soft", f"{y_:.1f}% correct|plain {n}|{x_:.2f} MB per second of video")
            p.label(x_, y_, n, dy=24)
    first = S[FIRST]
    p.dot(value(first), first["accuracy"]["mean"], "s3", tip(FIRST, first))
    p.dot(value(base), base["accuracy"]["mean"], "ink", tip(OFF, base))
    for t in THRESHOLDS:
        s = S[cosine_name(t)]
        below = S[mean_random(t)]["accuracy"]["mean"] > s["accuracy"]["mean"]
        p.label(value(s), s["accuracy"]["mean"], f"{t:.2f}", dy=22 if below and not rates else -14)
    return p.svg("Accuracy against " + xlabel.lower())


def difference_chart(S):
    ends = [v for n, s in S.items() if "vs_baseline" in s and n != FIRST
            for v in (s["vs_baseline"]["all"]["low"], s["vs_baseline"]["all"]["high"])]
    low, high = min(-4, 2 * math.floor(min(ends) / 2)), max(4, 2 * math.ceil(max(ends) / 2))
    step = 2 if high - low <= 20 else 4
    p = Plot((-.5, 3.5), (low, high), [(i, f"{t:.2f}") for i, t in enumerate(THRESHOLDS)],
             [(v, f"{v:+d}" if v else "0") for v in range(low, high + 1, step)], "Cosine threshold",
             "Points vs baseline")
    p.reference(0, "Baseline")
    p.reference(MARGIN, "2-point margin")
    for i, t in enumerate(THRESHOLDS):
        for dx, cls, n in ((-.1, "s1", cosine_name(t)), (.1, "s2", mean_random(t))):
            d = S[n]["vs_baseline"]["all"]
            p.whisker(i + dx, d["low"], d["high"], cls)
            p.dot(i + dx, d["mean"], cls, f"{fmt(d)}|{n}|points vs baseline, 95% interval")
    return p.svg("Accuracy difference from baseline by threshold")


def age_chart(S):
    marks = [1, 2, 3, 5, 10, 20, 30, 60, 120, 200]
    at = lambda m: math.log10(m)
    p = Plot((0, at(200)), (0, 100), [(at(m), m) for m in marks if m != 30],
             [(v, f"{v}%") for v in range(0, 101, 20)], "Token age in seconds, or older",
             "Delivered tokens")
    for k, t in enumerate(THRESHOLDS):
        s = S[cosine_name(t)]
        points = [(at(m), 100 * s["age_at_least"][m]) for m in marks]
        p.line(points, f"o{k}")
        for m, (x, y) in zip(marks, points):
            p.dot(x, y, f"o{k}", f"{y:.1f}%|cosine {t:.2f}|of delivered tokens are {m} s old or older")
    return p.svg("Share of delivered tokens by age")


def maps(S):
    top = max(max(S[cosine_name(t)]["position_longest_stale"]) for t in THRESHOLDS)
    out = []
    for t in THRESHOLDS:
        cells = "".join(
            f'<rect class="mark cell" tabindex="-1" x="{i%20*12}" y="{i//20*12}" width="11" height="11" '
            f'fill-opacity="{.06 + .94 * v / top:.2f}" data-tip="{v:.0f} s|row {i//20+1}, column {i%20+1}|'
            f'longest stale stretch, mean over videos"/>'
            for i, v in enumerate(S[cosine_name(t)]["position_longest_stale"]))
        out.append(f'<figure><svg viewBox="0 0 240 132" role="img" aria-label="Staleness by position, '
                   f'threshold {t:.2f}">{cells}</svg><figcaption>{t:.2f}</figcaption></figure>')
    return '<div class="maps">' + "".join(out) + f'</div><p class="note">Darkest is {top:.0f} s.</p>'


def table(head, rows):
    return ('<div class="scroll"><table><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


STYLE = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--s3:#00b894;
--o0:#84b9f3;--o1:#338ced;--o2:#1b64be;--o3:#0e3d7e}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#9c9c9c;
--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--o0:#cce3fd;--o1:#84b9f3;--o2:#338ced;--o3:#1757ac}}
:root[data-theme=dark]{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;
--s3:#00a888;--o0:#cce3fd;--o1:#84b9f3;--o2:#338ced;--o3:#1757ac}
body{margin:0 auto;padding:40px 20px;max-width:860px;font:16px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
h1{font-size:28px;line-height:1.25}h2{margin-top:44px;font-size:20px}.note,figcaption{color:var(--soft);font-size:14px}
svg{width:100%;height:auto;display:block}svg text{font-size:12px;fill:var(--soft)}svg text.strong{fill:var(--ink);font-weight:600}
.grid{stroke:var(--grid)}.ref{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.whisker{stroke-width:2}
.dot{stroke:var(--bg);stroke-width:2}.hit{fill:transparent}.mark:focus{outline:none}.mark:focus .dot,.mark:hover .dot{stroke:var(--ink)}
.line.s1,.whisker.s1{stroke:var(--s1)}.line.s2,.whisker.s2{stroke:var(--s2)}.dot.s1,i.s1{fill:var(--s1);background:var(--s1)}
.dot.s2,i.s2{fill:var(--s2);background:var(--s2)}.line.soft{stroke:var(--soft)}.dot.soft,i.soft{fill:var(--soft);background:var(--soft)}.dot.s3,i.s3{fill:var(--s3);background:var(--s3)}.dot.ink,i.ink{fill:var(--ink);background:var(--ink)}
.line.o0{stroke:var(--o0)}.line.o1{stroke:var(--o1)}.line.o2{stroke:var(--o2)}.line.o3{stroke:var(--o3)}
.dot.o0,i.o0{fill:var(--o0);background:var(--o0)}.dot.o1,i.o1{fill:var(--o1);background:var(--o1)}
.dot.o2,i.o2{fill:var(--o2);background:var(--o2)}.dot.o3,i.o3{fill:var(--o3);background:var(--o3)}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px;color:var(--soft)}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.maps{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px}figure{margin:0}.cell{fill:var(--s1)}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:6px 12px 6px 0;text-align:left;border-bottom:1px solid var(--grid);white-space:nowrap}
#tip{position:fixed;pointer-events:none;display:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:13px;box-shadow:0 2px 10px #0003}
#tip b{display:block;font-size:15px}#tip span{display:block;color:var(--soft)}
"""
SCRIPT = """
const tip=document.getElementById('tip');
function show(m,x,y){const [h,...r]=m.dataset.tip.split('|');tip.textContent='';const b=document.createElement('b');b.textContent=h;tip.append(b);
for(const t of r){const s=document.createElement('span');s.textContent=t;tip.append(s)}tip.style.display='block';
tip.style.left=Math.min(x+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(y+14,innerHeight-tip.offsetHeight-8)+'px'}
addEventListener('pointermove',e=>{const m=e.target.closest&&e.target.closest('.mark');m?show(m,e.clientX,e.clientY):tip.style.display='none'});
addEventListener('focusin',e=>{const m=e.target.closest('.mark');if(m){const r=m.getBoundingClientRect();show(m,r.right,r.top)}});
addEventListener('focusout',()=>tip.style.display='none');
"""


def report(S, answers, cost, text, rates):
    main = [n for n in S]
    pct = lambda d: f"{d['mean']:.1f}%"
    results = table(
        ["Policy", "Correct", "Current", "Recall", "vs baseline, 95% interval", "Tokens reused", "MB/s of video",
         "Relative L2", "Choices changed", "Questions better / worse"],
        [[n, pct(S[n]["accuracy"]), pct(S[n]["current"]), pct(S[n]["recall"]),
          fmt(S[n]["vs_baseline"]["all"]) if n != OFF else "–", f"{S[n]['reused']:.1%}",
          f"{S[n]['sent_bytes_per_second']/1e6:.3f}", f"{S[n]['relative_l2']:.2f}",
          pct(S[n]["choices_changed"]),
          f"{S[n]['questions']['better']} / {S[n]['questions']['worse']}" if n != OFF else "–"] for n in main])
    paired = table(["Threshold", "Cosine − random, accuracy", "Cosine − random, probability of right option",
                    "Cosine − baseline, probability", "Random − baseline, probability"],
                   [[f"{t:.2f}", fmt(S[cosine_name(t)]["vs_random"]["all"]),
                     fmt(S[cosine_name(t)]["vs_random"]["p_right"]),
                     fmt(S[cosine_name(t)]["vs_baseline"]["p_right"]),
                     fmt(S[mean_random(t)]["vs_baseline"]["p_right"])] for t in THRESHOLDS])
    kinds = table(["Policy", "Current vs baseline", "Recall vs baseline"],
                  [[n, fmt(S[n]["vs_baseline"]["current"]), fmt(S[n]["vs_baseline"]["recall"])]
                   for n in main if n != OFF])
    stale = table(["Policy", "Median stale stretch", "95th percentile", "Longest", "Tokens 10 s or older",
                   "Tokens 60 s or older"],
                  [[n, f"{s['stale_run']['median']} s", f"{s['stale_run']['p95']} s", f"{s['stale_run']['longest']} s",
                    f"{s['age_at_least'][10]:.1%}", f"{s['age_at_least'][60]:.1%}"]
                   for n, s in S.items() if n != OFF])
    shown = [OFF, *(f(t) for t in THRESHOLDS for f in (cosine_name, mean_random)), FIRST]
    moved = sorted((i for i in answers[OFF] if any(abs(answers[n][i]["score"] - answers[OFF][i]["score"]) > 1e-9
                                                   for n in shown if n != FIRST)),
                   key=lambda i: (int(answers[OFF][i]["video"]), i))
    questions = table(["Question", "Kind", *(n.replace(", mean of seeds", "") for n in shown)],
                      [["_".join(i.split("_")[-2:]), answers[OFF][i]["kind"],
                        *(f"{answers[n][i]['score']:.0%}" for n in shown)] for i in moved])
    overhead = table(["Work per group", "Median", "95th percentile"],
                     [[k, f"{v['median_ms']:.3f} ms", f"{v['p95_ms']:.3f} ms"]
                      for k, v in cost.items() if isinstance(v, dict)]) if cost else ""
    lines = legend(("s1", "Cosine reuse, labelled by threshold"), ("s2", "Random reuse, mean of 3 seeds"),
                   ("s3", "First group only"), ("ink", "Baseline"))
    top = math.ceil(max(s["reused"] for s in S.values()) * 5) / 5
    raw = S[OFF]["sent_bytes_per_second"] / 1e6
    body = f"""<h1>{text['title']}</h1>{text['lead']}
<h2>Accuracy against reuse</h2>{lines}
{accuracy_chart(S, lambda s: 100*s['reused'], (0, 100*top), [(v, f'{v}%') for v in range(0, int(100*top)+1, 20)], 'Visual tokens reused')}
<h2>Cosine reuse against random reuse</h2>{legend(("s1", "Cosine reuse"), ("s2", "Random reuse, same number of tokens in every group"))}
{difference_chart(S)}<p class="note">Bars are 95% bootstrap intervals over videos.</p>{paired}
<h2>Accuracy against bytes sent</h2>{lines + (legend(("soft", "Plain lower frame rate, from the earlier pilot")) if rates else "")}
{accuracy_chart(S, lambda s: s['sent_bytes_per_second']/1e6, (0, 1.2), [(v/10, f'{v/10:.1f}') for v in range(0, 13, 2)], 'MB per second of video', rates)}
<p class="note">Raw BF16 fresh tokens plus a 28-byte bitmap per group. Everything sent is {raw:.2f} MB per second.</p>
<h2>All policies</h2>{results}
<h2>Current and recall questions</h2>{kinds}
<h2>How old the delivered tokens get</h2>{legend(*((f"o{k}", f"Cosine {t:.2f}") for k, t in enumerate(THRESHOLDS)))}
{age_chart(S)}{stale}
<h2>Which positions go stale</h2><p>Each map is the 11 × 20 grid of visual tokens, shaded by the longest stretch without a fresh token.</p>{maps(S)}
<h2>Cost of the policy itself</h2>{overhead}{text['cost']}
{text['end']}
<h2>Questions whose score moved</h2><p class="note">{len(moved)} of {len(answers[OFF])} questions. Scores are the share of four option orders answered correctly.</p>{questions}"""
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{text["title"]}</title><style>{STYLE}</style><body>{body}<div id="tip"></div><script>{SCRIPT}</script></html>')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--overhead", type=Path)
    p.add_argument("--text", type=Path, help="JSON with title, lead, cost and end, as HTML")
    p.add_argument("--rates", type=Path, help="recorded frame-rate pilot on the same questions")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    answers, streams = load(a.files)
    S = summarize(answers, streams)
    cost = json.loads(a.overhead.read_text()) if a.overhead else None
    rates = frame_rates(a.rates, answers) if a.rates else None
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(dict(policies=S, overhead=cost, frame_rates=rates), indent=1) + "\n")
    text = dict(title="Visual token reuse", lead="", cost="", end="")
    if a.text:
        text.update(json.loads(a.text.read_text()))
    (a.out / "report.html").write_text(report(S, answers, cost, text, rates))
    for n, s in S.items():
        d = s.get("vs_baseline", {}).get("all")
        print(f"{n:<28}{s['accuracy']['mean']:6.1f}  cur {s['current']['mean']:5.1f} rec {s['recall']['mean']:5.1f}"
              f"  {fmt(d) if d else '':<24}{s.get('verdict', ''):<32}reuse {s['reused']:.3f} sent {s['sent_share']:.3f}"
              f" L2 {s['relative_l2']:.3f} changed {s['choices_changed']['mean']:.1f}%"
              + (f"  vs random {fmt(s['vs_random']['all'])}" if "vs_random" in s else ""))


if __name__ == "__main__":
    main()
