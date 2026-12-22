"""Build an HTML report comparing the frames each sampling rate gave the model.

Uses recorded StreamingBench results and local footage. Runs on the CPU and does
no inference. Judgements about the footage live in evals/sampling_notes.json.
"""
import argparse
import ast
import base64
import csv
import html
import io
import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np
from PIL import Image

from streamingbench import RATES, pairs
from streamvl.video import stream_pairs

TOP = max(RATES)
CAUSES = {'missing': 'Missing evidence', 'fresh': 'Stale view', 'pairing': 'Pairing',
          'extra': 'Extra frames', 'ambiguous': 'Ambiguous question', 'readout': 'Letter choice'}
VERDICTS = {'yes': 'supported', 'maybe': 'possible', 'no': 'no'}
esc = html.escape


def layout(time, fps):
    """What the harness gave the model: pairs of times, and a dropped last sample."""
    count = pairs(time, fps)
    shown = [(2 * i / fps, (2 * i + 1) / fps) for i in range(count)]
    dropped = 2 * count / fps if math.ceil(time * fps) % 2 else None
    return shown, dropped


def thumbnails(job):
    """WebP thumbnails of the exact frames, keyed by time on the fastest grid."""
    path, last, wanted = job
    out = {}
    count = math.ceil(last * TOP / 2)
    for (index, frames), _ in zip(stream_pairs(path, fps=TOP), range(count)):
        for offset, frame in enumerate(frames):
            t = (2 * index + offset) / TOP
            if t in wanted:
                width, quality = wanted[t]
                image = Image.fromarray(frame.transpose(1, 2, 0)).resize(
                    (width, width * 352 // 640), Image.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, 'WEBP', quality=quality)
                out[t] = base64.b64encode(buffer.getvalue()).decode()
    missing = set(wanted) - set(out)
    if missing:
        raise ValueError(f'{path}: no frames at {sorted(missing)[:5]}')
    return out


def rel(t, time):
    return f'−{time - t:g} s'


def frame(vid, t, time, events, dropped=False):
    hit = [e['label'] for e in events if e['start'] <= t < e['end']]
    which = [i for i, e in enumerate(events) if e['start'] <= t < e['end']]
    classes = 'f' + (f' hit h{which[0]}' if hit else '') + (' drop' if dropped else '')
    title = f'{t:g} s into the video' + (f'. {hit[0]}' if hit else '')
    note = '<em>not shown to model</em>' if dropped else ''
    return (f'<figure class="{classes}" data-t="{t:g}" title="{esc(title)}"><img data-k="{vid}:{t:g}" '
            f'alt="{esc(title)}"><figcaption>{rel(t, time)}{note}</figcaption></figure>')


def timeline(note, time):
    start, end = note['window'][0], time
    left, width, row = 62, 860, 24
    x = lambda t: left + (t - start) / (end - start) * (width - left - 14)
    height = row * len(RATES) + 58
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Sample times at each rate">']
    for i, e in enumerate(note['events']):
        a, b = max(e['start'], start), min(e['end'], end)
        parts.append(f'<rect class="ev e{i}" x="{x(a):.1f}" y="18" width="{x(b)-x(a):.1f}" height="{row*len(RATES)+6}"/>')
    for r, fps in enumerate(RATES):
        y = 34 + r * row
        parts.append(f'<text x="0" y="{y+4}">{fps:g} FPS</text><line class="lane" x1="{left}" x2="{x(end):.1f}" y1="{y}" y2="{y}"/>')
        shown, dropped = layout(time, fps)
        for a, b in shown:
            if b < start:
                continue
            parts.append(f'<line class="pair" x1="{x(max(a, start)):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}"/>')
            for t in (a, b):
                if t >= start:
                    parts.append(f'<circle cx="{x(t):.1f}" cy="{y}" r="{2.4 if fps == 8 else 3.6}"/>')
        if dropped is not None:
            parts.append(f'<circle class="dropped" cx="{x(dropped):.1f}" cy="{y}" r="4"/>')
    bottom = 18 + row * len(RATES) + 6
    parts.append(f'<line class="now" x1="{x(end):.1f}" x2="{x(end):.1f}" y1="12" y2="{bottom}"/>')
    step = next(s for s in (1, 2, 5) if (end - start) / s <= 12)
    ticks = [end - k * step for k in range(int((end - start) / step) + 1)
             if k != 1 or step / (end - start) * (width - left) > 70]
    for t in ticks:
        text = 'question' if t == end else f'−{end - t:g} s'
        anchor = 'end' if t == end else 'middle'
        parts.append(f'<text class="tick" text-anchor="{anchor}" x="{x(t):.1f}" y="{bottom+16}">{text}</text>')
    return ''.join(parts) + '</svg>'


def question(note, runs, options):
    time, vid = runs[2]['time'], runs[2]['video']
    events, start = note['events'], note['window'][0]
    letters = {text: 'ABCD'[i] for i, text in enumerate(options)}
    key = letters[runs[2]['answer']]
    a = runs[.5]['score'] - runs[2]['score'] <= -.5
    kind = '0.5 FPS worse than 2 FPS' if a else '8 FPS worse than slower rates'

    rows = []
    for fps in (0, *RATES):
        r = runs[fps]
        votes = ''.join(f'<b class="{"ok" if letters[c] == key else "bad"}">{letters[c]}</b>' for c in r['chosen'])
        if fps:
            shown, dropped = layout(time, fps)
            times = [t for p in shown for t in p]
            if r['pair_count'] != len(shown) or r['last_sample_grid_s'] != times[-1]:
                raise ValueError(f"{note['id']} at {fps} FPS does not match the recorded run")
            hits = ' / '.join(str(sum(e['start'] <= t < e['end'] for t in times)) for e in events)
            cells = (f'<td>{esc(r["said"])}</td><td>{rel(times[-1], time)}</td>'
                     f'<td>{rel(dropped, time) if dropped is not None else "none"}</td><td>{hits}</td><td>{len(times):,}</td>')
        else:
            cells = '<td class="dim">not asked</td><td></td><td></td><td></td><td>0</td>'
        rows.append(f'<tr><th>{f"{fps:g} FPS" if fps else "No video"}</th><td class="s s{int(r["score"]*4)}">'
                    f'{r["score"]:.0%}</td><td class="votes">{votes}</td>{cells}</tr>')

    final, sheet = [], []
    for fps in RATES:
        shown, dropped = layout(time, fps)
        final.append(f'<div><h5>{fps:g} FPS <span>{runs[fps]["score"]:.0%}</span></h5>'
                     f'{frame(vid, shown[-1][1], time, events)}</div>')
        body = ''
        for i, (t0, t1) in enumerate(shown):
            if t1 < start:
                continue
            stamp = f'<{(t0 + t1) / 2:.1f} seconds>'
            body += (f'<div class="p" title="One model input: two frames merged, stamped {esc(stamp)}">'
                     f'{frame(vid, t0, time, events)}{frame(vid, t1, time, events)}</div>')
        if dropped is not None:
            body += f'<div class="p lone">{frame(vid, dropped, time, events, True)}</div>'
        earlier = sum(t1 < start for _, t1 in shown) * 2
        sheet.append(f'<details {"open" if fps <= 2 else ""}><summary>{fps:g} FPS <span>{runs[fps]["score"]:.0%} correct · '
                     f'{len(shown) * 2 - earlier} frames here, {earlier} earlier</span></summary>'
                     f'<div class="sheet r{str(fps).replace(".", "_")}">{body}</div></details>')
    history, _ = layout(time, .5)
    strip = ''.join(f'<div class="p">{frame(vid, x, time, events)}{frame(vid, y, time, events)}</div>' for x, y in history)
    legend = ''.join(f'<span class="k k{i}">{esc(e["label"])}, {rel(e["start"], time)} to '
                     f'{"the question" if e["end"] >= time else rel(e["end"], time)}</span>' for i, e in enumerate(events))
    chips = ''.join(f'<li class="{v}"><b>{CAUSES[c]}</b> {VERDICTS[v]}</li>' for c, v in note['causes'].items())
    opts = ''.join(f'<li class="{"key" if l == key else ""}"><b>{l}</b> {esc(o)}{" <i>correct answer</i>" if l == key else ""}</li>'
                   for o, l in letters.items())
    return f'''<section id="q{note['id']}">
<p class="meta">Sample {note['id']} · {esc(runs[2]['task'])} · asked at {time} s · {kind}</p>
<h2>{esc(runs[2]['question'])}</h2>
<ol class="opts">{opts}</ol>
<p class="lead">{esc(note['verdict'])}</p>
<ul class="chips">{chips}</ul>
<dl><dt>In the footage</dt><dd>{esc(note['seen'])}</dd><dt>What it suggests</dt><dd>{esc(note['why'])}</dd>
<dt>Still uncertain</dt><dd>{esc(note['open'])}</dd></dl>
<h3>Answers by rate</h3>
<div class="scroll"><table><thead><tr><th></th><th>Score</th><th>Four votes</th><th>Free-form answer</th><th>Last frame seen</th>
<th>Dropped frame</th><th>Event frames</th><th>Total frames</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h3>When each rate looked</h3><p class="legend">{legend}</p>
<div class="scroll">{timeline(note, time)}</div>
<h3>Last frame each rate saw</h3><div class="final">{''.join(final)}</div>
<h3>Frames shown, from {time - start:g} s before the question</h3>{''.join(sheet)}
<details><summary>Whole history at 0.5 FPS <span>all {len(history) * 2} frames; faster rates include these times</span></summary>
<div class="sheet mini">{strip}</div></details>
</section>'''


CSS = '''
:root{--bg:#f7f8f8;--card:#fff;--ink:#1b2426;--dim:#5d6b6e;--line:#d8dfe0;--e0:#d98200;--e1:#2878b8;--ok:#1b7a4b;--bad:#b03a3a;--soft:#eef2f2}
@media(prefers-color-scheme:dark){:root{--bg:#14191a;--card:#1c2324;--ink:#e6ecec;--dim:#9aa8aa;--line:#344042;--e0:#f0a53a;--e1:#62aee6;--ok:#5cc391;--bad:#ea8080;--soft:#253032}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main,header{max-width:1120px;margin:auto;padding:24px 20px}h1{font-size:30px;line-height:1.2;margin:16px 0 8px;text-wrap:balance}h2{font-size:23px;line-height:1.3;margin:4px 0 12px}
h3{font-size:16px;margin:28px 0 8px}p,dd,li{max-width:75ch}section{border-top:2px solid var(--line);padding:32px 0;scroll-margin-top:48px}
nav{position:sticky;top:0;z-index:2;background:var(--card);border-bottom:1px solid var(--line);overflow-x:auto;white-space:nowrap;padding:8px 20px}nav a{margin-right:14px}
a{color:var(--e1)}.meta,.dim,summary span,h5 span,.legend{color:var(--dim)}.meta{margin:0;font-size:14px}.lead{font-size:19px;font-weight:600}
.opts{list-style:none;padding:0;margin:0}.opts li{padding:2px 0}.opts .key{font-weight:600}.opts i{color:var(--ok);font-style:normal;font-size:14px;margin-left:6px}
.chips{list-style:none;padding:0;display:flex;flex-wrap:wrap;gap:6px}.chips li{border:1px solid var(--line);border-radius:4px;padding:2px 9px;font-size:14px}.chips .yes{border-color:var(--e0);border-width:2px}.chips .no{color:var(--dim)}.chips .no b{font-weight:400}
dt{font-weight:600;margin-top:10px}dd{margin:0}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}thead th{color:var(--dim);font-weight:500}tbody th{white-space:nowrap}
.s{font-weight:600}.s4{background:color-mix(in srgb,var(--ok) 30%,transparent)}.s3{background:color-mix(in srgb,var(--ok) 17%,transparent)}.s2{background:var(--soft)}.s1{background:color-mix(in srgb,var(--bad) 15%,transparent)}.s0{background:color-mix(in srgb,var(--bad) 28%,transparent)}
.votes{white-space:nowrap}.votes b{margin-right:5px}.ok{color:var(--ok)}.bad{color:var(--bad);text-decoration:underline}
svg{width:100%;min-width:640px;display:block}svg text{fill:var(--ink);font-size:12px}svg .tick{fill:var(--dim)}svg circle{fill:var(--ink)}svg .dropped{fill:var(--card);stroke:var(--bad);stroke-width:2}
svg .lane{stroke:var(--line)}svg .pair{stroke:var(--ink);stroke-width:3;opacity:.45}svg .now{stroke:var(--bad);stroke-width:2}.ev{opacity:.25}.e0{fill:var(--e0)}.e1{fill:var(--e1)}
.k{margin-right:16px}.k:before{content:"";display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:-1px;opacity:.6}.k0:before{background:var(--e0)}.k1:before{background:var(--e1)}
.final{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}@media(max-width:640px){.final{grid-template-columns:repeat(2,1fr)}}h5{margin:0 0 4px;font-size:14px}
figure{margin:0;cursor:zoom-in}figure img{display:block;width:100%;aspect-ratio:20/11;background:var(--soft);outline:1px solid var(--line)}figcaption{font-size:12px;color:var(--dim);font-variant-numeric:tabular-nums}
.hit img{outline:3px solid var(--e0);outline-offset:-3px}.h1 img{outline-color:var(--e1)}.drop img{opacity:.45}.drop em{display:block;color:var(--bad);font-style:normal}
details{border-bottom:1px solid var(--line);padding:8px 0}summary{cursor:pointer;font-weight:600}summary span{font-weight:400;font-size:14px;margin-left:8px}
.sheet{display:flex;flex-wrap:wrap;gap:8px;padding:10px 0}.p{display:grid;grid-template-columns:1fr 1fr;gap:2px;width:330px;max-width:100%;border:1px solid var(--line);padding:3px;background:var(--card)}.lone{width:168px;grid-template-columns:1fr;border-style:dashed}
.r4 .p,.r8 .p{width:212px}.r4 .lone,.r8 .lone{width:108px}.mini .p{width:150px}.mini figcaption{font-size:10px}
dialog{border:0;padding:0;background:#000;color:#fff;max-width:96vw}dialog img{display:block;width:min(960px,96vw)}dialog p{margin:8px 12px}dialog::backdrop{background:rgba(0,0,0,.8)}
'''
JS = '''
const F=JSON.parse(document.getElementById('frames').textContent),src=k=>'data:image/webp;base64,'+F[k];
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.src=src(e.target.dataset.k);io.unobserve(e.target)}}),{rootMargin:'600px'});
document.querySelectorAll('img[data-k]').forEach(i=>io.observe(i));
const d=document.querySelector('dialog'),im=d.querySelector('img'),cap=d.querySelector('p');let set=[],at=0;
const show=()=>{const f=set[at];im.src=src(f.querySelector('img').dataset.k);cap.textContent=f.querySelector('figcaption').firstChild.textContent+' from the question. '+f.title+'. Left and right arrows step through this rate.'};
document.addEventListener('click',e=>{const f=e.target.closest('figure');if(!f)return;set=[...f.closest('.sheet,.final').querySelectorAll('figure')];at=set.indexOf(f);show();d.showModal()});
d.addEventListener('click',()=>d.close());document.addEventListener('keydown',e=>{if(!d.open)return;const s={ArrowLeft:-1,ArrowRight:1}[e.key];if(s){at=Math.max(0,Math.min(set.length-1,at+s));show()}});
'''


def overview(notes, runs):
    def total(ids, fps, sign=0):
        diffs = [runs[i][fps]['score'] - runs[i][2]['score'] for i in ids]
        return sum(d for d in diffs if not sign or d * sign > 0)
    slow = [n['id'] for n in notes if runs[n['id']][.5]['score'] - runs[n['id']][2]['score'] <= -.5]
    rows = ''
    for n in notes:
        r = runs[n['id']]
        rows += (f'<tr><th><a href="#q{n["id"]}">{n["id"]}</a></th>' + ''.join(
            f'<td class="s s{int(r[f]["score"]*4)}">{r[f]["score"]:.0%}</td>' for f in RATES)
            + f'<td>{esc(n["verdict"])}</td></tr>')
    matrix = ''
    for n in notes:
        matrix += f'<tr><th><a href="#q{n["id"]}">{n["id"]}</a></th>' + ''.join(
            f'<td class="{"dim" if n["causes"][c] == "no" else ""}">{"<b>supported</b>" if n["causes"][c] == "yes" else VERDICTS[n["causes"][c]]}</td>' for c in CAUSES) + '</tr>'
    ages = ''
    for age in (1, 2, 3, 4):
        ids = [i for i, r in runs.items() if r[.5]['time'] - r[.5]['last_sample_grid_s'] == age]
        dropped = 'yes' if age > 2 else 'no'
        ages += (f'<tr><th>{age} s</th><td>{dropped}</td><td>{len(ids)}</td>'
                 f'<td>{100 * statistics.mean(runs[i][.5]["score"] - runs[i][2]["score"] for i in ids):+.1f}</td></tr>')
    rest = []
    chosen = {n['id'] for n in notes}
    for i, r in runs.items():
        s = {f: r[f]['score'] for f in RATES}
        if i not in chosen and (s[.5] < s[2] or s[8] < max(s[.5], s[2])):
            rest.append(f'<tr><th>{i}</th>' + ''.join(f'<td class="s s{int(s[f]*4)}">{s[f]:.0%}</td>' for f in RATES)
                        + f'<td>{esc(r[2]["question"])}</td></tr>')
    heads = ''.join(f'<th>{f:g}</th>' for f in RATES)
    return f'''<header><h1>Why accuracy changes with sampling rate</h1>
<p>StreamingBench development split, 110 questions, recorded results only. No new inference was run. This covers the {len(notes)} questions where 0.5 FPS scores at least 50 points below 2 FPS, or 8 FPS scores at least 50 points below the better of 0.5 and 2 FPS.</p>
<p><b>At 0.5 FPS, most of the loss fits evidence the model never clearly saw.</b> {len(slow)} of the 110 questions account for {-total(slow, .5):g} of the {-total(runs, .5):g} question-points it loses to 2 FPS overall. In four of them the deciding moment falls in the last few seconds, after its final frame. In the fifth, the deciding object is barely visible.</p>
<p><b>At 8 FPS, missing or stale evidence is ruled out.</b> Its frames include every frame the slower rates saw, and newer ones. The cause of these drops is not established. In 203_4 and 209_3 the model describes the right answer in words, then picks a wrong letter. Several others are debatable questions.</p>
<p><b>8 FPS is not clearly worse overall.</b> Against 2 FPS it loses {-total(runs, 8, -1):g} question-points and gains {total(runs, 8, 1):g}.</p>
<h3>Questions covered</h3><div class="scroll"><table><thead><tr><th>Sample</th>{heads}<th>Finding</th></tr></thead><tbody>{rows}</tbody></table></div>
<h3>Which causes fit</h3><p class="dim">“Supported” means the footage and scores agree with it, not that it is proven. “Possible” means these results cannot test it. “No” means ruled out, or nothing points to it.</p>
<div class="scroll"><table><thead><tr><th>Sample</th>{''.join(f'<th>{c}</th>' for c in CAUSES.values())}</tr></thead><tbody>{matrix}</tbody></table></div>
<h3>Staleness is not a general explanation</h3><p>If an old view always hurt, 0.5 FPS would fall further behind 2 FPS as its last frame got older. Across all 110 questions there is no clear trend. It matters when something decisive happens in the gap, as in the examples here.</p>
<div class="scroll"><table><thead><tr><th>Age of last frame at 0.5 FPS</th><th>Last sample dropped</th><th>Questions</th><th>Points vs 2 FPS</th></tr></thead><tbody>{ages}</tbody></table></div>
<h3>How to read the frames</h3><ul><li>Each box is one model input: two frames merged into one set of tokens. Times count back from the question.</li>
<li>An orange or blue outline marks a frame inside an event interval, matching the timeline. Claude set the intervals by eye from the footage at 8 FPS. Two counts such as 2 / 0 are for the two events in order.</li>
<li>Faded frames were sampled but dropped because they had no partner. This only happens at 1 FPS and below here.</li>
<li>“Four votes” are the choices when the options were shown in four orders, relabelled to the original letters. A score of 50% means two of four.</li>
<li>Click any frame to enlarge it. Thumbnails are smaller than the 640 × 352 the model received.</li></ul>
<h3>Limits</h3><ul><li>The questions were picked because their scores differ, so some differences will be chance. One changed vote moves a score by 25 points.</li>
<li>Letter scores were saved as choices, not probabilities, so near-ties cannot be told from confident errors.</li>
<li>Pairing changes with rate even when the frames match: a pair spans 2 s at 0.5 FPS and 0.125 s at 8 FPS. History length changes too. Separating them needs new inference.</li>
<li>The free-form answer came from a differently worded prompt, so a mismatch with the letter choice is a clue, not proof of a scoring fault.</li>
<li>Event intervals and judgements are Claude’s alone and need a second look.</li></ul>
<details><summary>{len(rest)} smaller differences, not analysed <span>one vote of four</span></summary><div class="scroll"><table><thead><tr><th>Sample</th>{heads}<th>Question</th></tr></thead><tbody>{''.join(rest)}</tbody></table></div></details></header>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path, help='full output of streamingbench.py, with question text')
    p.add_argument('--csv', type=Path, default=ROOT / 'data/sb/questions.csv')
    p.add_argument('--map', type=Path, default=ROOT / 'data/sb/map.json')
    p.add_argument('--notes', type=Path, default=ROOT / 'evals/sampling_notes.json')
    p.add_argument('--out', type=Path, default=ROOT / 'results/sampling-report.html')
    a = p.parse_args()
    notes, mapping, runs = json.loads(a.notes.read_text()), json.loads(a.map.read_text()), {}
    for line in a.results.read_text().splitlines():
        r = json.loads(line)
        runs.setdefault(r['id'].split('sample_')[1], {})[r['fps']] = r
    chosen = {n['id'] for n in notes}
    picked = {i for i, r in runs.items() if r[.5]['score'] - r[2]['score'] <= -.5
              or r[8]['score'] - max(r[.5]['score'], r[2]['score']) <= -.5}
    if picked != chosen:
        raise ValueError(f'notes do not cover the selection rule: {picked ^ chosen}')
    with a.csv.open(encoding='utf-8', newline='') as f:
        options = {i: [o[2:].strip() for o in ast.literal_eval(r['options'])] for r in csv.DictReader(f)
                   if (i := r['question_id'].split('sample_')[1]) in chosen}

    wanted = {}  # large thumbnails in the detailed window, small ones for older history
    for n in notes:
        time, vid = runs[n['id']][2]['time'], runs[n['id']][2]['video']
        times = wanted.setdefault(vid, {})
        for fps in RATES:
            shown, dropped = layout(time, fps)
            for t in [t for pair in shown for t in pair] + ([dropped] if dropped is not None else []):
                if t >= n['window'][0] - 2 / fps or t == shown[-1][1]:
                    times[t] = (384, 62)
                elif fps == .5:
                    times.setdefault(t, (150, 45))
    jobs = [(mapping[str(v)], max(t) + 1 / TOP, t) for v, t in wanted.items()]
    with ProcessPoolExecutor(5) as pool:
        frames = {f'{v}:{t:g}': data for v, found in zip(wanted, pool.map(thumbnails, jobs)) for t, data in found.items()}
    nav = '<nav><a href="#top">Summary</a>' + ''.join(f'<a href="#q{n["id"]}">{n["id"]}</a>' for n in notes) + '</nav>'
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Why accuracy changes with sampling rate</title><style>{CSS}</style></head><body id="top">{nav}'
            + overview(notes, runs) + '<main>' + ''.join(question(n, runs[n['id']], options[n['id']]) for n in notes)
            + f'</main><dialog><img alt="Enlarged frame"><p></p></dialog><script type="application/json" id="frames">{json.dumps(frames)}</script><script>{JS}</script></body></html>')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page)
    print(f'{a.out}: {len(notes)} questions, {len(frames)} frames, {a.out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
