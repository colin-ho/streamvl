"""Can the model use something it saw 25 minutes ago? See modal_runs/modal_recall.py.

  blind   the questions without any video, to see how guessable they are
  recall  earlier-event questions asked right away, right away after 25 minutes of
          other video, 10 minutes later and 25 minutes later
  timing  work per second of video at 2 fps and at 1 fps plus the newest pair
  look    thumbnails of the unrelated videos (CPU only)
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.compelling import EXTENDED, FULL, answer, feed, frames_ahead, load, needed, reference, sampled_frames
from scripts.limits import by_video, prompt, save, say
from scripts.live_omission import VISUAL
from scripts.questions import path, questions
from scripts.streamingbench import pairs
from streamvl.video import latest_samples

OUT = Path("/out")
CLIP, BLOCK, CLIPS = 180, 300, 3  # seconds per clip and block, clips per block
SOON, LATE = 600, 1500  # seconds of other video
TIED = re.compile(r"\b(right now|just|at the (start|beginning)|initially|first few seconds)\b", re.I)
UNRELATED = (("181", "30"), ("89", "31"))  # no cooking or house tours, unlike the clips
MINUTE = 60
# Name: (fps, visual tokens kept per pair, add the newest 2 fps pair).
POLICIES = {"all": (2, 220, False), "drop44": (2, 124, False), "1fps+newest": (1, 220, True)}


def recall_questions():
    items = [q for q in questions("sb101") + questions("ovo")
             if q["kind"] == "recall" and q["time"] < CLIP and not TIED.search(q["question"])]
    if len(items) != 203 or len({q["video"] for q in items}) != 125:
        raise ValueError(f"selection changed: {len(items)} questions")
    return items


def source(video):
    return video.split("/")[0] if "/" in video else "streamingbench"


def slot(qs):
    """Whole even seconds a clip takes up, so 1 fps pairs line up with the clip after it."""
    n = pairs(qs[-1]["time"], 2)
    return n + n % 2


def blocks(groups):
    """Into the first block with room and no clip from the same source, commonest source first."""
    out, common = [], Counter(map(source, groups))
    for v in sorted(groups, key=lambda v: (-common[source(v)], source(v), -slot(groups[v]), v)):
        for b in out:
            if (len(b) < CLIPS and sum(slot(groups[x]) for x in b) + slot(groups[v]) <= BLOCK
                    and source(v) not in map(source, b)):
                b.append(v)
                break
        else:
            out.append([v])
    return out


def scoped(q, start, now):
    """The question as asked at `now`, naming the part of the stream its clip covers."""
    return dict(q, time=now, question=f"This question is about the video between {start:g} and "
                                      f"{start + q['time']:g} seconds. {q['question']}")


def blind(out):
    import torch
    from streamvl.memory import MemorySession
    items = recall_questions()
    engine, scorer = load(torch)
    with torch.inference_mode():
        rows = [dict(id=q["id"], video=q["video"], task=q["task"], score=got["score"], chosen=got["chosen"])
                for q in items for got in [scorer.ask(MemorySession(engine), q, q["question"], blind=True)]]
    save(out / "blind.json", rows)
    saved = reference()
    say(f"BLIND {len(rows)} questions, score {sum(r['score'] for r in rows) / len(rows):.4f},",
        f"saved with video {sum(saved[r['id']]['score'] for r in rows) / len(rows):.4f},",
        f"guessing uniformly {sum(1 / (1 + len(q['wrong'])) for q in items) / len(items):.4f}")
    say("DONE blind")


def recall(index, workers, out, smoke):
    import torch
    from streamvl.memory import MemorySession
    groups, saved = by_video(recall_questions()), reference()
    mine = blocks(groups)[index::workers]
    if smoke:
        mine = mine[:2]
    clips = [v for b in mine for v in b]
    lead = [f"AutoEvalMetaData/{n}.mp4" for n in UNRELATED[index % 2]]
    if set(lead) & set(groups):
        raise ValueError("unrelated video is also asked about")
    ends = {v: int(max(p["time"] for p in saved.values() if p["video"] == v)) for v in lead}
    engine, scorer = load(torch)
    jobs = [(ROOT / "data/ovo/videos" / v, 2 * ends[v], (FULL,)) for v in lead]
    jobs += [(path(groups[v][0]), needed(groups[v][-1]["time"]), (FULL,)) for v in clips]
    encoder = MemorySession(engine, fps=2, max_pairs=1)
    encode = lambda frames: encoder._encode_pair(frames)[0].cpu()
    other, clip, ahead = {1: [], 2: []}, {}, []  # features per rate; raw frames for the newest pair
    say(len(mine), "blocks,", len(clips), "clips,", sum(len(groups[v]) for v in clips), "questions")

    with torch.inference_mode():
        for name, frames in zip(lead + clips, frames_ahead(jobs)):
            f = frames[FULL]
            if name in groups:
                t = groups[name][-1]["time"]
                clip[name] = {2: [encode(f[2 * k:2 * k + 2]) for k in range(pairs(t, 2))],
                              1: [encode(f[sampled_frames(k, 1)]) for k in range(pairs(t, 1))], "frames": f}
            else:
                ahead.extend(f[:len(f) - len(f) % 4])
        import numpy as np
        ahead = np.stack(ahead[:2 * LATE])
        if len(ahead) != 2 * LATE:
            raise ValueError("not enough unrelated video")
        other[2] = [encode(ahead[2 * k:2 * k + 2]) for k in range(LATE)]
        other[1] = [encode(ahead[sampled_frames(k, 1)]) for k in range(LATE // 2)]
        every = other[1] + other[2] + [x for c in clip.values() for r in (1, 2) for x in c[r]]
        if any(len(x) != VISUAL for x in every):
            raise ValueError("unexpected visual grid")
        say("ENCODED")

        def session(fps):
            s = MemorySession(engine, fps=fps, max_pairs=1)
            s.grid, s.memory_start, s.max_tokens = encoder.grid, 0, EXTENDED
            for l in s.state._split_layers()[1]:
                l.max_length = EXTENDED
            return s

        def ask(s, q, v, start, now, newest=None, plain=False):
            """`newest` is (raw frames, seconds into them that `now` falls on)."""
            asked = dict(q, time=now) if plain else scoped(q, start, now)
            if newest is not None:
                frames, local = newest
                late = latest_samples(local, 2)
                stamps = tuple(now - local + i / 2 for i in late)
                if stamps[1] > (2 * s.newest + 1) / s.fps:
                    before = s.state.length
                    with s.refreshed(stamps, frames[list(late)], now):
                        row = answer(scorer, s, q, prompt(asked, s.latest_stamp))
                    if s.state.length != before:
                        raise ValueError("the temporary pair leaked")
                    return dict(row, video=v, task=q["task"], asked=now, start=start)
            return dict(answer(scorer, s, q, prompt(asked, s.latest_stamp)), video=v, task=q["task"],
                        asked=now, start=start)

        def right_away(name, before):
            """Each clip on its own, after `before` seconds of other video."""
            fps, keep, newest = POLICIES[name]
            per, rows, s = 2 // fps, [], session(fps)
            if before:
                feed(torch, s, other[fps], 0, before // per, keep, f"0:other{index % 2}")
            snap = s.state.save() if before else None
            for v in clips:
                c, done = s if before else session(fps), 0
                for q in groups[v]:
                    stop = pairs(q["time"], fps)
                    feed(torch, c, clip[v][fps], done, stop, keep, f"0:{v}", offset=before // per)
                    done = stop
                    rows.append(ask(c, q, v, before, before + q["time"],
                                    (clip[v]["frames"], q["time"]) if newest else None))
                if before:
                    s.state.restore(snap)
                    s.newest = before // per - 1
            return rows

        def later(name):
            """Whole blocks, then other video, asked after SOON and again after LATE seconds of it."""
            fps, keep, newest = POLICIES[name]
            per, rows = 2 // fps, {SOON: [], LATE: []}
            for b in mine:
                s, at, begins = session(fps), 0, {}
                for v in b:
                    begins[v] = at
                    feed(torch, s, clip[v][fps], 0, len(clip[v][fps]), keep, f"0:{v}", offset=at // per)
                    at += slot(groups[v])
                fed = 0
                for delay in (SOON, LATE):
                    feed(torch, s, other[fps], fed, delay // per, keep, f"0:other{index % 2}", offset=at // per)
                    fed = delay // per
                    rows[delay] += [ask(s, q, v, begins[v], at + delay, (ahead, delay) if newest else None)
                                    for v in b for q in groups[v]]
                del s
            return rows

        def latest_minute():
            rows = {"now": [], "after": [], SOON: [], LATE: []}
            for v in clips:
                for q in groups[v]:
                    stop = pairs(q["time"], 2)
                    for column, before in (("now", 0), ("after", LATE)):
                        s = session(2)
                        if before and stop < MINUTE:
                            feed(torch, s, other[2], before - (MINUTE - stop), before)
                        feed(torch, s, clip[v][2], max(0, stop - MINUTE), stop, offset=before)
                        rows[column].append(ask(s, q, v, before, before + q["time"]))
            for b in mine:
                at, begins = 0, {}
                for v in b:
                    begins[v] = at
                    at += slot(groups[v])
                for delay in (SOON, LATE):
                    s = session(2)
                    feed(torch, s, other[2], delay - MINUTE, delay, offset=at)
                    rows[delay] += [ask(s, q, v, begins[v], at + delay) for v in b for q in groups[v]]
            return rows

        def keep_rows(name, column, rows, start):
            save(out / f"recall/{'smoke-' if smoke else ''}{index}-{name}-{column}.json", rows)
            say(f"CELL {name} {column}", len(rows), "questions, score",
                f"{sum(r['score'] for r in rows) / len(rows):.4f},",
                f"tokens up to {max(r['tokens'] for r in rows)}, {time.perf_counter() - start:.0f}s,",
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

        if smoke:  # original wording, no other video: must repeat the saved run
            same = []
            for v in clips:
                s, done = session(2), 0
                for q in groups[v]:
                    feed(torch, s, clip[v][2], done, pairs(q["time"], 2))
                    done = pairs(q["time"], 2)
                    same.append(ask(s, q, v, 0, q["time"], plain=True)["chosen"] == saved[q["id"]]["chosen"])
            say("PARITY", sum(same), "of", len(same))
        for name in POLICIES:
            for column, before in (("now", 0), ("after", LATE)):
                start = time.perf_counter()
                keep_rows(name, column, right_away(name, before), start)
                torch.cuda.empty_cache()
            start = time.perf_counter()
            for column, rows in later(name).items():
                keep_rows(name, column, rows, start)
            torch.cuda.empty_cache()
        start = time.perf_counter()
        for column, rows in latest_minute().items():
            keep_rows("minute", column, rows, start)
    say("DONE recall", index)


def timing(out, smoke):
    """One stream, one pair per call, encoding included. As fast as possible, not paced."""
    from statistics import mean, median
    import torch
    from streamvl.memory import MemorySession
    seconds = 120 if smoke else 1080
    marks = [m for m in (60, 600, 1080) if m <= seconds]
    ask = "Describe what is happening in the latest frames in one short sentence."
    engine, _ = load(torch)
    f = next(frames_ahead([(ROOT / "data/ovo/videos/AutoEvalMetaData/44.mp4", 2 * seconds, (FULL,))]))[FULL]

    def run(fps, stop):
        s = MemorySession(engine, fps=fps, max_pairs=1)
        s.memory_start, per, spent, seen = 0, 2 // fps, [], {}
        for k in range(stop // per):
            frames = f[sampled_frames(k, fps)] if fps == 1 else f[2 * k:2 * k + 2]
            torch.cuda.synchronize()
            start = time.perf_counter()
            x, _ = s._encode_pair(frames)
            s._append([s.stamp(k)], [x])
            torch.cuda.synchronize()
            s.newest = k
            spent.append((time.perf_counter() - start) * 1e3)
            now = (k + 1) * per
            if now in marks:
                waits = []
                for _ in range(5):
                    start = time.perf_counter()
                    if fps == 2:
                        waits.append(s.ask_memory(ask, 2).ttft_ms)
                    else:
                        late = latest_samples(now, 2)
                        with s.refreshed(tuple(i / 2 for i in late), f[list(late)], now):
                            ready = (time.perf_counter() - start) * 1e3
                            waits.append(ready + s.ask_memory(ask, 2).ttft_ms)
                recent = spent[-(60 // per):]
                seen[now] = dict(ms_per_second=sum(recent) / 60, ms_per_pair=mean(recent),
                                 ttft=median(waits), tokens=s.state.length)
        return seen

    rows = []
    with torch.inference_mode():
        for fps in (2, 1):
            run(fps, 60)
        say("WARM")
        for rep in range(1 if smoke else 3):
            for fps in (2, 1) if rep % 2 == 0 else (1, 2):
                for mark, r in run(fps, seconds).items():
                    rows.append(dict(rep=rep, fps=fps, mark=mark, **r))
                    say("TIMING", json.dumps({k: round(v, 2) for k, v in rows[-1].items()}))
    save(out / f"timing{'-smoke' if smoke else ''}.json", rows)
    say("DONE timing")


def look(out):
    import numpy as np
    videos = [n for pair in UNRELATED for n in pair]
    jobs = [(ROOT / f"data/ovo/videos/AutoEvalMetaData/{n}.mp4", 1600, ((160, 96),)) for n in videos]
    out.mkdir(parents=True, exist_ok=True)
    for n, frames in zip(videos, frames_ahead(jobs)):
        np.save(out / f"look-{n}.npy", frames[(160, 96)][::40])
        say("LOOK", n)
    say("DONE look")


if __name__ == "__main__":
    job, name, *rest = sys.argv[1:]
    small = rest[-1:] == ["smoke"]
    if job == "recall":
        recall(int(rest[0]), int(rest[1]), OUT / name, small)
    elif job == "timing":
        timing(OUT / name, small)
    else:
        {"blind": blind, "look": look}[job](OUT / name)
