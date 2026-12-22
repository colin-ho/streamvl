"""Plan or score a matched, causal StreamingBench pilot. Planning needs only Python."""
import argparse
import ast
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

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


def load(path, split, first=201):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CSV changed. Verify the release and schema before changing DIGEST.")
    groups = defaultdict(list)
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            vid = int(row['question_id'].rsplit('_', 2)[1])
            t = seconds(row['time_stamp'])
            if not first <= vid < first + 50 or not 4 < t <= 240:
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


def evaluate(groups, mapping, output, rates):
    import torch
    from accuracy import Scorer, Engine, MemorySession, REVISION, stream_pairs
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), output.open('x') as out:
        engine = Engine()
        scorer = Scorer(engine)
        for vid, questions in groups.items():
            for fps in rates:
                session = MemorySession(engine, fps=fps, max_pairs=1)
                source = stream_pairs(mapping[str(vid)], fps=fps)
                count = 0
                ms = Counter()
                torch.cuda.reset_peak_memory_stats()
                for q in questions:
                    target = pairs(q['time'], fps)
                    while count < target:
                        item = next(source, None)
                        if item is None or item[0] != count:
                            raise ValueError(f"Missing group {count} in video {vid} at {fps} FPS")
                        ms.update(session.add_pair(*item))
                        count += 1
                    prompt = (f"Question time: {q['time']} seconds. Latest video pair: "
                              f"{session.stamp(session.newest)}. {q['question']}")
                    score = scorer.ask(session, q, prompt)
                    row = dict(**q, **score, video=vid, fps=fps, revision=REVISION,
                               pair_count=count, visual_tokens=count * len(session.pairs[count-1]),
                               history_tokens=session.state.length,
                               last_sample_grid_s=(2*count-1)/fps,
                               ingest_cumulative_ms=dict(ms),
                               peak_allocated_bytes=torch.cuda.max_memory_allocated())
                    print(json.dumps(row), file=out, flush=True)
                source.close()
                del session
                print(f'Completed {vid} at {fps} fps', flush=True)
    summary(output)


def summary(path):
    by_rate = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        by_rate[r['fps']][r['id']] = r
    if not by_rate or len({frozenset(g) for g in by_rate.values()}) != 1:
        raise ValueError("Empty or unmatched runs. Check for interrupted evaluation.")
    for fps, group in sorted(by_rate.items()):
        def acc(clue):
            values = [r['score'] for r in group.values() if not clue or r['clue'] == clue]
            return f'{statistics.mean(values):.1%}' if values else 'n/a'
        print(f"{fps:g} fps, n={len(group)}, all {acc(None)}, concurrent {acc('Concurrent')}, prior {acc('Prior')}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--first', type=int, choices=(1, 101, 201, 301), default=201)
    p.add_argument('--split', choices=['dev', 'heldout', 'all'], default='dev')
    p.add_argument('--map', type=Path, help='JSON mapping video numbers to local file paths')
    p.add_argument('--out', type=Path)
    p.add_argument('--rates', nargs='+', type=float, choices=RATES, default=RATES)
    p.add_argument('--smoke', action='store_true', help='first video of the selected split')
    a = p.parse_args()
    groups = load(a.csv, a.split, a.first)
    if a.smoke:
        groups = dict(list(groups.items())[:1])
    items = [q for qs in groups.values() for q in qs]
    print(len(groups), 'videos,', len(items), 'questions', Counter(q['clue'] for q in items))
    print(Counter(q['task'] for q in items))
    for fps in a.rates:
        ages = [q['time'] - (2*pairs(q['time'], fps)-1)/fps for q in items]
        print(f'{fps:g} fps, median / max newest sample age {statistics.median(ages):g} / {max(ages):g} s')
    if bool(a.map) != bool(a.out):
        p.error('Provide both --map and --out to run inference, neither to plan')
    if a.map:
        mapping = json.loads(a.map.read_text())
        for vid in groups:
            if not Path(mapping[str(vid)]).is_file():
                p.error(f'Missing video {vid}')
        evaluate(groups, mapping, a.out, a.rates)


if __name__ == '__main__':
    main()
