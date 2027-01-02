"""What each step of streams.py costs in accuracy.

  python experiments/streams_accuracy.py run <out> <step> [<part> <parts>]    one step on every video, or one part of them
  python experiments/streams_accuracy.py collect <out>/<step>...              writes results/streams_accuracy.csv
  python experiments/streams_accuracy.py report                               prints the post's numbers from it

There are two sets of multiple-choice questions: the 1,151 on StreamingBench and OVO-Bench, and for a long history, 280 on
LVBench whose answer is shown in the first minutes, asked right away and again 10 minutes later. Steps that compute the same
bits as the one before them have the same accuracy, so they needn't run.

Video is added as in streams.py, a second at a time, and in `batch` for five videos in one pass.
"""
import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from experiments.common import (FULL, OUT, RESULTS, Scorer, Scores, answer, by_video, frames_ahead, keep_masks, load, needed,
                                pairs, recorded, save, say, split)
from experiments.data import path, questions
from experiments.lvbench import QUESTIONS, VIDEOS
from experiments.streams import FEWEST, GROUP, KEEP, NAMES, Pipeline, release

LATER = 600      # seconds between asking an LVBench question right away and asking it again
LONGEST = 1140   # seconds of video before the last question, at most
TOGETHER = 5     # videos in one pass in `batch`
TABLE = RESULTS / "streams_accuracy.csv"
SETS = {"short": 1151, "now": 280, "later": 280}


def everything():
    """{(source, video): its questions by time}, and {(source, video): its file}."""
    asked = [dict(q, column="short") for source in ("sb101", "ovo") for q in questions(source)]
    files = {(q["source"], q["video"]): path(q) for q in asked}
    for q in json.loads(QUESTIONS.read_text()):
        if q["column"] == "now":
            asked += [dict(q, source="lvbench"), dict(q, source="lvbench", column="later", time=q["time"] + LATER)]
            files["lvbench", q["video"]] = VIDEOS / f"{q['video']}.mp4"
    return by_video([dict(q, video=(q["source"], q["video"])) for q in asked]), files


@torch.inference_mode()
def play(pipeline, scorer, videos):
    """Play videos side by side, [(name, questions, embeddings)], and ask each question at its time. Returns the answers per video."""
    group, batch = "group" in pipeline.on, "batch" in pipeline.on
    sessions, left, rows = [pipeline.session() for _ in videos], [list(qs) for _, qs, _ in videos], [[] for _ in videos]
    due = lambda todo: pairs(todo[0]["time"], 2)  # the seconds of video that the next question sees
    for k in range(max(pairs(qs[-1]["time"], 2) for _, qs, _ in videos) + 1):
        with pipeline.without_graphs():  # some questions have as many tokens as a second of video
            for s, todo, mine in zip(sessions, left, rows):
                while todo and due(todo) == k:
                    q = todo.pop(0)
                    mine.append(dict(answer(scorer, s, q), column=q["column"]))
        playing = [n for n, todo in enumerate(left) if todo]
        # The first second creates a stream's states, which a pass for several streams can't
        with pipeline.fused.one_pass() if batch and k and len(playing) >= FEWEST else nullcontext():
            for n in playing:
                s, (name, _, embeddings) = sessions[n], videos[n]
                if not group or (k + 1) % GROUP == 0 or due(left[n]) == k + 1:
                    new = range(s.newest + 1, k + 1)
                    s._append([s.stamp(i) for i in new], [embeddings[i] for i in new], keep_visual=keep_masks(new, KEEP, f"0:{name}"))
                    s.newest = k
    for s in sessions:
        release(s)
    return rows


def run(out, step, part=0, parts=1):
    groups, files = everything()
    file = lambda v: out / step / f"{v[0]}-{v[1].replace('/', '_')}.json"
    todo = [v for v in split(groups, lambda qs: qs[-1]["time"] + 10 * len(qs), parts)[part] if not file(v).exists()]
    engine, pipeline, waiting = load(), None, []
    scorer, size = Scorer(engine), TOGETHER if step == "batch" else 1
    jobs = [(files[v], needed(groups[v][-1]["time"]), (FULL,)) for v in todo]
    for n, (v, (frames, _)) in enumerate(zip(todo, frames_ahead(jobs, workers=9, ahead=8)), 1):
        with torch.inference_mode():
            embeddings, grid = engine.encode_pairs(frames[FULL], 5)
        if not pipeline:
            pipeline = Pipeline(engine, grid, LONGEST)
            pipeline.switch(step)
        waiting.append((v, embeddings))
        if len(waiting) == size or n == len(todo):  # neighbours have similar lengths, so most passes have all of them
            for (v, _), rows in zip(waiting, play(pipeline, scorer, [(v[1], groups[v], e) for v, e in waiting])):
                save(file(v), dict(source=v[0], video=v[1], rows=rows))
            waiting.clear()
            torch.cuda.empty_cache()
            say("VIDEO", n, "of", len(todo), *v)


def collect(folders):
    """One row per question and time it was asked, with each step's letters."""
    table, steps = {}, [f.name for f in folders]
    for folder in folders:
        for got in recorded(folder).values():
            for row in got["rows"]:
                table.setdefault((got["source"], got["video"], row["id"], row["column"]), {})[folder.name] = row["letters"]
    with TABLE.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "video", "id", "column", *steps])
        writer.writerows([*k, *(letters.get(s, "") for s in steps)] for k, letters in sorted(table.items()))


def report():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    for column, count in SETS.items():
        some = Scores([r for r in rows if r["column"] == column])
        print(f"\n{column}: {len(some.rows)} of {count} questions, {len({(r['source'], r['video']) for r in some.rows})} videos")
        for step, name in NAMES.items():
            if all(r.get(step) for r in some.rows):
                # float8's point of comparison is flash3
                bases = [b for b in ("baseline", "flash3") if b != step and all(r.get(b) for r in some.rows)]
                print(f"  {name}: {some.mean(step)}", "; ".join(f"{some.change(step, b)} against {b}" for b in bases))


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "report":
        report()
    elif job == "collect":
        collect([OUT / f for f in rest])
    else:
        run(OUT / rest[0], rest[1], *map(int, rest[2:]))
        say("DONE", *rest)
