"""Questions about real long videos, asked right away and 25 minutes later. See modal_runs/modal_lvbench.py.

  select  pick the questions, after checking every video file against its annotation
  blind   the questions with no visual input
  recall  one shard of videos: every token, 44% dropped, only the latest minute
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.compelling import EXTENDED, FULL, answer, feed, frames_ahead, load, needed
from scripts.limits import by_video, prompt, save, say, split
from scripts.live_omission import VISUAL

OUT = Path("/out")
VIDEOS = OUT / "videos"
LATER = 1500  # seconds between the evidence and the second time a question is asked
EARLY_LENGTH, EARLY_END = 120, 420
RECENT_LENGTH, RECENT = 60, (1500, 2700)
MINUTE = 60
KEEPS = {"all": VISUAL, "drop44": 124}
CLOCK = re.compile(r"\b\d{1,3}:\d{2}\b")  # questions that name a time give the answer's place away


def seconds(text):
    total = 0
    for part in text.strip().split(":"):
        total = total * 60 + int(part)
    return total


def evidence(text):
    """(start, end) in seconds, or None if the annotation has no usable range."""
    try:
        start, end = map(seconds, text.split("-"))
    except ValueError:
        return None
    return (start, end) if start <= end else None


def parse(q):
    """Question text, the right option and the wrong ones."""
    text, *options = re.split(r"\n\([A-D]\) ?", q["question"])
    options = [o.strip() for o in options]
    if len(options) != 4 or q["answer"] not in list("ABCD"):
        raise ValueError(f"unexpected format: {q['uid']}")
    right = options.pop("ABCD".index(q["answer"]))
    return text.strip(), right, options


def select(videos, lengths, drops=None):
    """One row per time a question is asked. `lengths` are the seconds each file really has.

    Evidence times are whole seconds and include their last one, so a question is asked
    one second after the time given as the end.
    """
    drops, rows = Counter() if drops is None else drops, []
    for v in videos:
        key, stated = v["key"], v["video_info"]["duration_minutes"] * 60
        if key not in lengths or abs(lengths[key] - stated) > 5:
            drops["video missing or another cut"] += 1
            continue
        end_of_video = min(lengths[key], stated)
        for q in v["qa"]:
            span = evidence(q["time_reference"])
            if span is None or CLOCK.search(q["question"]):
                drops["no evidence time, or names a time"] += 1
                continue
            text, right, wrong = parse(q)
            if len({o.lower() for o in (right, *wrong)}) != 4:
                drops["repeated options"] += 1
                continue
            length, asked = span[1] - span[0], span[1] + 1
            row = dict(id=f"{key}:{q['uid']}", video=key, kind=v["type"], task=q["question_type"],
                       question=text, answer=right, wrong=wrong, evidence=list(span))
            if length <= EARLY_LENGTH and span[1] <= EARLY_END and asked + LATER <= end_of_video:
                rows += [dict(row, column="now", time=asked), dict(row, column="later", time=asked + LATER)]
            elif length <= RECENT_LENGTH and RECENT[0] <= span[1] <= RECENT[1] and asked <= end_of_video:
                rows.append(dict(row, column="recent", time=asked))
    if len({(r["id"], r["column"]) for r in rows}) != len(rows):
        raise ValueError("repeated question ids")
    return rows


def choose():
    import av
    lengths = {}
    for f in sorted(VIDEOS.glob("*.mp4")):
        with av.open(str(f)) as c:
            s = c.streams.video[0]
            lengths[f.stem] = float(s.duration * s.time_base) if s.duration else c.duration / av.time_base
    drops = Counter()
    rows = select([json.loads(l) for l in (OUT / "lv.jsonl").open()], lengths, drops)
    save(OUT / "questions.json", rows)
    for column in ("now", "later", "recent"):
        got = [r for r in rows if r["column"] == column]
        say("SELECTED", column, len(got), "questions,", len({r["video"] for r in got}), "videos, asked at",
            min(r["time"] for r in got), "to", max(r["time"] for r in got))
    say(len(lengths), "files,", dict(drops), f"{sum(q[-1]['time'] for q in by_video(rows).values()) / 3600:.1f} hours")
    say("DONE select")


def blind(out):
    import torch
    from streamvl.memory import MemorySession
    items = [q for q in json.loads((OUT / "questions.json").read_text()) if q["column"] != "later"]
    engine, scorer = load(torch)
    with torch.inference_mode():
        rows = [dict(id=q["id"], video=q["video"], column=q["column"], score=got["score"], chosen=got["chosen"])
                for q in items for got in [scorer.ask(MemorySession(engine), q, q["question"], blind=True)]]
    save(out / "blind.json", rows)
    for column in ("now", "recent"):
        got = [r["score"] for r in rows if r["column"] == column]
        say(f"BLIND {column} {len(got)} questions, score {sum(got) / len(got):.4f}, guessing uniformly 0.25")
    say("DONE blind")


def recall(index, workers, out, smoke):
    import torch
    from streamvl.memory import MemorySession
    groups = by_video(json.loads((OUT / "questions.json").read_text()))
    if smoke:  # one video reaching the longest history, one typical
        order = sorted(groups, key=lambda v: groups[v][-1]["time"])
        videos = [order[-1], order[len(order) // 2]]
    else:
        videos = split(groups, lambda qs: 30 + qs[-1]["time"] * (1 + .0003 * qs[-1]["time"]), workers)[index]
    folder = out / ("smoke" if smoke else "recall")
    videos = [v for v in videos if not (folder / f"{v}.json").exists()]
    say(len(videos), "videos,", sum(len(groups[v]) for v in videos), "asks")
    engine, scorer = load(torch)
    encoder = MemorySession(engine, fps=2, max_pairs=1)

    def session():
        s = MemorySession(engine, fps=2, max_pairs=1)
        s.grid, s.memory_start, s.max_tokens = encoder.grid, 0, EXTENDED
        for l in s.state._split_layers()[1]:
            l.max_length = EXTENDED  # lift the native 262,144-token cap
        return s

    def ask(s, q, policy):
        if s.newest + 1 != q["time"]:
            raise ValueError("history does not end at the question")
        return dict(answer(scorer, s, q, prompt(q, s.latest_stamp)), video=q["video"], kind=q["kind"],
                    policy=policy, column=q["column"], asked=q["time"], evidence=q["evidence"])

    jobs = [(VIDEOS / f"{v}.mp4", needed(groups[v][-1]["time"]), (FULL,)) for v in videos]
    with torch.inference_mode():
        waited = time.perf_counter()
        for n, (v, frames) in enumerate(zip(videos, frames_ahead(jobs)), 1):
            qs, f, spent = groups[v], frames[FULL], {}
            t = time.perf_counter()
            spent["decode"] = t - waited
            features = [encoder._encode_pair(f[2 * k:2 * k + 2])[0].cpu() for k in range(qs[-1]["time"])]
            if any(len(x) != VISUAL for x in features):
                raise ValueError("unexpected visual grid")
            spent["encode"], rows = time.perf_counter() - t, []
            for policy, keep in KEEPS.items():
                t, s, done = time.perf_counter(), session(), 0
                for q in qs:
                    if q["time"] > done:
                        feed(torch, s, features, done, q["time"], keep, f"0:{v}")
                        done = q["time"]
                    rows.append(ask(s, q, policy))
                spent[policy] = time.perf_counter() - t
                del s
                torch.cuda.empty_cache()
            t = time.perf_counter()
            for q in qs:
                s = session()
                feed(torch, s, features, max(0, q["time"] - MINUTE), q["time"])
                rows.append(ask(s, q, "minute"))
            spent["minute"] = time.perf_counter() - t
            save(folder / f"{v}.json", rows)
            mean = lambda p: sum(r["score"] for r in rows if r["policy"] == p) / len(qs)
            say(f"VIDEO {n}/{len(videos)} {v} to {qs[-1]['time']}s, {len(qs)} asks,",
                *(f"{p} {mean(p):.2f}" for p in (*KEEPS, "minute")),
                "tokens up to", {p: max(r["tokens"] for r in rows if r["policy"] == p) for p in KEEPS},
                "seconds", {k: round(x) for k, x in spent.items()},
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            waited = time.perf_counter()
    say("DONE recall", index)


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "select":
        choose()
    elif job == "blind":
        blind(OUT / rest[0])
    else:
        recall(int(rest[1]), int(rest[2]), OUT / rest[0], rest[-1] == "smoke")
