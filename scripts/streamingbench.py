"""Plan or score a matched, causal StreamingBench pilot. Planning needs only Python.

Get the questions and videos with `fetch_videos.py sb201`.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUESTIONS = ROOT / "data/sb/questions.csv"

RATES = (.25, .5, 1, 2, 4, 8)
DIGEST = '0121417a71e1dcf367222ae97e9512e3e99725d72e60d50760a050816ccd58da'


def seconds(stamp):
    fields = list(map(int, stamp.split(':')))
    if len(fields) not in (2, 3) or not all(0 <= x < 60 for x in fields[-2:]):
        raise ValueError(stamp)
    return sum(x * 60**i for i, x in enumerate(reversed(fields)))


def pairs(at, fps):
    # Count samples strictly before T, then discard any unpaired last sample.
    return math.ceil(at * fps) // 2


def video(number):
    return ROOT / f"data/sb/videos/sample_{number}/video.mp4"


def load(path, split, first=201, last=240):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CSV changed. Verify the release and schema before changing DIGEST.")
    groups = defaultdict(list)
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            vid = int(row['question_id'].rsplit('_', 2)[1])
            t = seconds(row['time_stamp'])
            if not first <= vid < first + 50 or not 4 < t <= last:
                continue
            if split != 'all' and (vid % 5 == 0) != (split == 'heldout'):
                continue
            options = ast.literal_eval(row['options'])
            if len(options) != 4 or any(not s.startswith(c + '.') for s, c in zip(options, 'ABCD')):
                raise ValueError(row['question_id'])
            options = [s[2:].strip() for s in options]
            if len(set(options)) != 4:
                raise ValueError(row['question_id'])
            answer = options.pop('ABCD'.index(row['answer']))
            groups[vid].append(dict(id=row['question_id'], time=t, task=row['task_type'],
                                    clue=row['temporal_clue_type'], question=row['question'],
                                    answer=answer, wrong=options))
    return {k: sorted(v, key=lambda q: q['time']) for k, v in sorted(groups.items())}


def decode_grid(path, count, fps):
    """The first `count` frames on the `fps` grid. Slower rates are exact subsets."""
    import numpy as np
    from streamvl.video import stream_pairs
    source = stream_pairs(path, fps=fps)
    groups = [frames for _, (_, frames) in zip(range(math.ceil(count / 2)), source)]
    source.close()
    if len(groups) * 2 < count:
        raise ValueError(f"{path} ends before frame {count} at {fps} FPS")
    return np.concatenate(groups)


def evaluate(groups, output, rates):
    import torch
    from scripts.scoring import SHORT, Scorer
    from streamvl.engine import REVISION, Engine
    from streamvl.memory import MemorySession
    output.parent.mkdir(parents=True, exist_ok=True)
    top = max(rates)
    with torch.inference_mode(), output.open('x') as out:
        engine = Engine()
        scorer, blind = Scorer(engine), MemorySession(engine)

        def write(q, **fields):
            print(json.dumps(dict(**q, revision=REVISION, **fields)), file=out, flush=True)

        for vid, questions in groups.items():
            # Decode once, so every rate sees the same pixels at shared times.
            last = questions[-1]['time']
            needed = max(int((2 * pairs(last, r) - 1) * top / r) + 1 for r in rates)
            start = time.perf_counter()
            grid = decode_grid(video(vid), needed, top)
            decode_ms = (time.perf_counter() - start) * 1e3
            # Discarded work: compiles kernels, and wakes the GPU after decoding.
            warm = MemorySession(engine, fps=top, max_pairs=1)
            for i in range(4):
                warm.add_pair(i, grid[2*i:2*i+2])
                warm.ask_memory(SHORT, 8)
            for q in questions:
                write(q, video=vid, fps=0, **scorer.ask(blind, q, q['question'], blind=True))
            del warm
            blind.state = None
            for fps in rates:
                stride = int(top / fps)
                session = MemorySession(engine, fps=fps, max_pairs=1)
                count = 0
                ms = Counter()
                torch.cuda.reset_peak_memory_stats()
                for q in questions:
                    target = pairs(q['time'], fps)
                    while count < target:
                        ms.update(session.add_pair(count, grid[[2*count*stride, (2*count+1)*stride]]))
                        count += 1
                    ingest_peak = torch.cuda.max_memory_allocated()
                    prompt = (f"Question time: {q['time']} seconds. Latest video pair: "
                              f"{session.stamp(session.newest)}. {q['question']}")
                    score = scorer.ask(session, q, prompt)
                    said = session.ask_memory(prompt + SHORT, 32, clock=False)
                    linear, full = session.state.tensors()
                    write(q, **score, video=vid, fps=fps, pair_count=count,
                          visual_tokens=count * len(session.pairs[count-1]),
                          history_tokens=session.state.length,
                          last_sample_grid_s=(2*count-1)/fps,
                          ingest_cumulative_ms=dict(ms),
                          decode_video_ms=decode_ms, decoded_until_s=needed / top,
                          linear_state_bytes=sum(t.nbytes for t in linear),
                          kv_bytes=sum(t.nbytes for t in full),
                          ingest_peak_bytes=ingest_peak,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          said=said.text, ttft_ms=said.ttft_ms, step_ms=said.step_ms)
                del session, linear, full
            print(f'Completed {vid}', flush=True)
    summary(output)


def read(path):
    by_rate = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        by_rate[r['fps']][r['id']] = r
    if not by_rate or len({frozenset(g) for g in by_rate.values()}) != 1:
        raise ValueError("Empty or unmatched runs. Check for interrupted evaluation.")
    return dict(sorted(by_rate.items()))


def interval(by_video, draws=4000):
    """95% bootstrap interval of the mean over questions, resampling whole videos."""
    rng, videos = random.Random(0), list(by_video.values())
    means = sorted(statistics.mean(x for v in rng.choices(videos, k=len(videos)) for x in v)
                   for _ in range(draws))
    return means[int(.025 * draws)], means[int(.975 * draws)]


def summary(path, reference=2):
    by_rate = read(path)
    first = next(iter(by_rate.values())).values()
    label = lambda fps: f'{fps:g} fps' if fps else 'no video'
    head = ''.join(f'{label(f):>10}' for f in by_rate)

    print(f"\naccuracy, chance 25%\n{'':<32}{'n':>4}{head}")
    cuts = [('all', None, None)] + [(c, 'clue', c) for c in sorted({r['clue'] for r in first})]
    cuts += [(t, 'task', t) for t, _ in Counter(r['task'] for r in first).most_common()]
    for name, key, value in cuts:
        cells = [[r['score'] for r in g.values() if key is None or r[key] == value]
                 for g in by_rate.values()]
        print(f'{name:<32}{len(cells[0]):>4}' + ''.join(f'{statistics.mean(c):>10.1%}' for c in cells))

    if reference in by_rate:
        print(f'\npaired difference from {reference} fps, 95% interval over videos')
        for fps, group in by_rate.items():
            diffs = defaultdict(list)
            for k, r in group.items():
                diffs[r['video']].append(r['score'] - by_rate[reference][k]['score'])
            mean = statistics.mean(d for v in diffs.values() for d in v)
            low, high = interval(diffs)
            print(f'{label(fps):>10} {mean:+.1%} ({low:+.1%} to {high:+.1%})')

    print(f"\n{'cost':<10}{'ingest ms':>11}{'% real':>8}{'visual':>9}{'kv MB':>8}{'peak':>7}"
          f"{'TTFT ms':>10}{'p95':>7}{'step ms':>9}{'p95':>7}\n"
          f"{'':<10}{'/video s':>11}{'time':>8}{'tok/s':>9}{'/min':>8}{'GB':>7}")
    p95 = lambda x: sorted(x)[round(.95 * (len(x) - 1))]
    for fps, group in by_rate.items():
        if not fps:
            continue
        final = {}  # counters are cumulative, so use each video's last question
        for r in group.values():
            if r['time'] >= final.get(r['video'], r)['time']:
                final[r['video']] = r
        span = sum(r['time'] for r in final.values())
        ingest = sum(sum(r['ingest_cumulative_ms'].values()) for r in final.values()) / span
        ttft = [r['ttft_ms'] for r in group.values()]
        steps = [s for r in group.values() for s in r['step_ms']]
        print(f"{label(fps):<10}{ingest:>11.1f}{ingest/10:>8.1f}"
              f"{sum(r['visual_tokens'] for r in final.values())/span:>9.0f}"
              f"{sum(r['kv_bytes'] for r in final.values())/span*60/1e6:>8.0f}"
              f"{max(r['ingest_peak_bytes'] for r in group.values())/1e9:>7.1f}"
              f"{statistics.median(ttft):>10.1f}{p95(ttft):>7.1f}"
              f"{statistics.median(steps):>9.1f}{p95(steps):>7.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first', type=int, choices=(1, 101, 201, 301), default=201)
    p.add_argument('--split', choices=['dev', 'heldout', 'all'], default='dev')
    p.add_argument('--out', type=Path, help='run inference and save it here; without it, only plan')
    p.add_argument('--summarize', type=Path, help='only report on an existing output file')
    p.add_argument('--rates', nargs='+', type=float, choices=RATES, default=RATES)
    p.add_argument('--smoke', action='store_true', help='first video of the selected split')
    a = p.parse_args()
    if a.summarize:
        return summary(a.summarize)
    groups = load(QUESTIONS, a.split, a.first)
    if a.smoke:
        groups = dict(list(groups.items())[:1])
    items = [q for qs in groups.values() for q in qs]
    print(len(groups), 'videos,', len(items), 'questions', Counter(q['clue'] for q in items))
    print(Counter(q['task'] for q in items))
    for fps in a.rates:
        ages = [q['time'] - (2*pairs(q['time'], fps)-1)/fps for q in items]
        print(f'{fps:g} fps, median / max newest sample age {statistics.median(ages):g} / {max(ages):g} s')
    if a.out:
        for vid in groups:
            if not video(vid).is_file():
                p.error(f'Missing video {vid}')
        evaluate(groups, a.out, a.rates)


if __name__ == '__main__':
    main()
