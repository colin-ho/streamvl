"""LVBench questions about real long videos, asked as soon as the answer has been shown and 25 minutes later.

  python experiments/lvbench.py fetch <chunk 1-14>...   downloads the videos
  python experiments/lvbench.py select                  picks the questions, once every video is there
  python experiments/lvbench.py run <out> [shard shards] [smoke]
  python experiments/lvbench.py blind <out>             the questions without video
  python experiments/lvbench.py pack <out>              writes results/lvbench.csv
  python experiments/lvbench.py report                  prints the post's tables from it

The model answers from the full history (`all`), the full history with 44% of tokens dropped (`drop44`), or
60 frame pairs: the latest minute, pairs spread evenly over the video, or half of each (`mix`).

LVBench is CC BY-NC-SA 4.0 (no commercial use). Both downloads are pinned to one revision.
"""
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import av
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (FULL, OUT, RESULTS, ROOT, VISUAL, Scorer, Scores, answer, by_video, feed, frames_ahead,
                                keep_masks, load, needed, save, say, split)
from streamvl.session import MemorySession

DATA = ROOT / "data/lvbench"
VIDEOS, ANNOTATIONS, QUESTIONS = DATA / "videos", DATA / "lvbench.jsonl", DATA / "questions.json"
HUB = "https://huggingface.co/datasets/"
MIRROR = HUB + "lmms-eval/LVBench/resolve/a2ee023e44e4bc39c5f66442d63fee365370b4de/video_chunks/videos_chunk_{:03d}.zip"
SOURCE = HUB + "zai-org/LVBench/resolve/0caedb92002cc268bad486449e551c76f0485670/video_info.meta.jsonl"
DIGEST = "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f"

LATER = 1500  # seconds between the first and second time a question is asked
EARLY_LENGTH, EARLY_END = 120, 420
RECENT_LENGTH, RECENT = 60, (1500, 2700)
PAIRS = 60
EXTENDED = 1_000_000  # tokens; the model card's ceiling is 1,010,000
WINDOW = 262_144  # tokens in the native window
CLOCK = re.compile(r"\b\d{1,3}:\d{2}\b")  # questions that name a time give the answer's place away
COLUMNS = ("now", "later", "recent")
STATES = ("all", "drop44", "minute", "spread", "mix")
ABOUT = ("id", "column", "video", "kind", "time", "start", "end")


# ---- data

def curl(url, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", url, "-o", str(file)], check=True)


def fetch(chunk):
    """Copy the videos of one archive, named by their id only."""
    archive = DATA / f"{chunk}.zip"
    curl(MIRROR.format(chunk), archive)
    VIDEOS.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            name = Path(m.filename)
            target = VIDEOS / f"{name.stem}.mp4"
            if name.suffix != ".mp4" or not re.fullmatch(r"[\w-]{11}", name.stem) or \
                    target.exists() and target.stat().st_size == m.file_size:
                continue
            part = target.with_suffix(".part")
            with z.open(m) as a, part.open("wb") as b:
                shutil.copyfileobj(a, b, 1 << 22)
            part.replace(target)
    archive.unlink()
    say("FETCHED", chunk)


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


def select(videos, lengths, drops):
    """One row per time a question is asked. `lengths` are the seconds each file really has.

    Evidence times are whole seconds and include their last one, so a question is asked one second after its
    evidence ends. Short evidence early in a long video is asked about twice, `now` and `later`. Short evidence
    after 25 minutes is asked about once, `recent`.
    """
    rows = []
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
            row = dict(id=f"{key}:{q['uid']}", video=key, kind=v["type"], start=span[0], end=span[1],
                       question=text, answer=right, wrong=wrong)
            if length <= EARLY_LENGTH and span[1] <= EARLY_END and asked + LATER <= end_of_video:
                rows += [dict(row, column="now", time=asked), dict(row, column="later", time=asked + LATER)]
            elif length <= RECENT_LENGTH and RECENT[0] <= span[1] <= RECENT[1] and asked <= end_of_video:
                rows.append(dict(row, column="recent", time=asked))
    if len({(r["id"], r["column"]) for r in rows}) != len(rows):
        raise ValueError("repeated question ids")
    return rows


def choose():
    curl(SOURCE, ANNOTATIONS)
    if hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("LVBench's questions changed")
    lengths, drops = {}, Counter()
    for f in sorted(VIDEOS.glob("*.mp4")):
        with av.open(str(f)) as c:
            s = c.streams.video[0]
            lengths[f.stem] = float(s.duration * s.time_base) if s.duration else c.duration / av.time_base
    rows = select([json.loads(l) for l in ANNOTATIONS.open()], lengths, drops)
    save(QUESTIONS, rows)
    say(len(lengths), "videos, asks:", dict(Counter(r["column"] for r in rows)), "dropped:", dict(drops))


# ---- runs

def spread(count, stop):
    """`count` pairs spread evenly over [0, stop), always with the first and the newest."""
    if stop <= count:
        return list(range(stop))
    return [round(i * (stop - 1) / (count - 1)) for i in range(count)]


def choices(stop):
    """The pairs each short state is built from, for a question asked `stop` seconds in."""
    half = PAIRS // 2
    return {"minute": list(range(max(0, stop - PAIRS), stop)),
            "spread": spread(PAIRS, stop),
            "mix": spread(half, max(0, stop - half)) + list(range(max(0, stop - half), stop))}


def run(out, index=0, workers=1, smoke=False):
    groups = by_video(json.loads(QUESTIONS.read_text()))
    if smoke:  # one video reaching the longest history, one typical
        order = sorted(groups, key=lambda v: groups[v][-1]["time"])
        videos = [order[-1], order[len(order) // 2]]
    else:
        videos = split(groups, lambda qs: 30 + qs[-1]["time"] * (1 + .0003 * qs[-1]["time"]), workers)[index]
    videos = [v for v in videos if not (out / f"{v}.json").exists()]
    engine = load()
    scorer, encoder = Scorer(engine), MemorySession(engine, fps=2, max_pairs=1)
    say(len(videos), "videos,", sum(len(groups[v]) for v in videos), "asks")

    def session():
        s = MemorySession(engine, fps=2, max_pairs=1)
        s.grid, s.max_tokens = encoder.grid, EXTENDED
        for layer in s.state._split_layers()[1]:
            layer.max_length = EXTENDED
        return s

    def ask(s, q, state):
        if s.newest + 1 != q["time"]:
            raise ValueError("history does not end at the question")
        return dict(answer(scorer, s, q), column=q["column"], state=state)

    jobs = [(VIDEOS / f"{v}.mp4", needed(groups[v][-1]["time"]), (FULL,)) for v in videos]
    with torch.inference_mode():
        for n, (v, (frames, _)) in enumerate(zip(videos, frames_ahead(jobs)), 1):
            qs, f, rows = groups[v], frames[FULL], []
            features = [encoder._encode_pair(f[2 * k:2 * k + 2])[0].cpu() for k in range(qs[-1]["time"])]
            if any(len(x) != VISUAL for x in features):
                raise ValueError("unexpected visual grid")
            for state, keep in (("all", VISUAL), ("drop44", 124)):
                s, done = session(), 0
                for q in qs:
                    if q["time"] > done:
                        new = range(done, q["time"])
                        feed(s, features, new, keep_masks(new, keep, f"0:{v}"))
                        done = q["time"]
                    rows.append(ask(s, q, state))
                del s
                torch.cuda.empty_cache()
            for q in qs:
                for state, pairs in choices(q["time"]).items():
                    s = session()
                    feed(s, features, pairs)
                    rows.append(ask(s, q, state))
            save(out / f"{v}.json", rows)
            say(f"VIDEO {n}/{len(videos)} {v} to {qs[-1]['time']} s, {len(qs)} asks",
                {p: round(sum(r["score"] for r in rows if r["state"] == p) / len(qs), 2) for p in STATES},
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    say("DONE", index)


def blind(out):
    engine = load()
    scorer, session = Scorer(engine), MemorySession(engine)
    with torch.inference_mode():
        rows = [dict(id=q["id"], column=q["column"], state="none", tokens=0,
                     letters=scorer.ask(session, q, q["question"], blind=True)["letters"])
                for q in json.loads(QUESTIONS.read_text())]
    save(out / "blind.json", rows)
    say("DONE blind")


# ---- report

def write(asks, answers):
    """One row per ask: the letters chosen from each state, and the tokens in the two long ones."""
    rows = {(q["id"], q["column"]): {k: q[k] for k in ABOUT} for q in asks}
    for a in answers:
        row = rows[a["id"], a["column"]]
        if a["state"] in row:
            raise ValueError(f"{a['id']} twice")
        row[a["state"]] = a["letters"]
        if a["state"] in ("all", "drop44"):
            row[a["state"] + " tokens"] = a["tokens"]
    with (RESULTS / "lvbench.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, [*ABOUT, *STATES, "none", "all tokens", "drop44 tokens"], lineterminator="\n")
        out.writeheader()
        out.writerows(rows.values())


def report():
    with (RESULTS / "lvbench.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    got = {c: Scores([r for r in rows if r["column"] == c]) for c in COLUMNS}
    print("Asked      ", *(f"{c:>8}" for c in COLUMNS))
    print("questions  ", *(f"{len(got[c].rows):8}" for c in COLUMNS))
    print("videos     ", *(f"{len({r['video'] for r in got[c].rows}):8}" for c in COLUMNS))
    for s in (*STATES, "none"):
        print(f"{s:11}", *(f"{got[c].mean(s):>8}" for c in COLUMNS))

    print("\nDifference in points, with a 95% interval over videos")
    for a, b in (("all", "minute"), ("all", "spread"), ("all", "mix"), ("drop44", "all"), ("drop44", "minute"),
                 ("mix", "minute"), ("spread", "minute")):
        print(f"  {a} - {b}:", *(f"{c} {got[c].change(a, b)} " for c in COLUMNS))

    print("\nThe same questions 25 minutes later")
    right_away = {r["id"]: r for r in got["now"].rows}
    for s in STATES[:3]:
        both = Scores([dict(r, before=right_away[r["id"]][s]) for r in got["later"].rows])
        print(f"  {s}: {both.change(s, 'before')}")

    inside = got["recent"].where(lambda r: int(r["drop44 tokens"]) <= WINDOW)
    print(f"\nRecent questions where drop44 stays within the native window: {len(inside.rows)}, "
          f"drop44 - minute {inside.change('drop44', 'minute')}")


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "fetch":
        for chunk in rest:
            fetch(int(chunk))
    elif job == "select":
        choose()
    elif job == "run":
        name, *rest = rest
        small = rest[-1:] == ["smoke"]
        run(OUT / name, *map(int, rest[:-1] if small else rest), smoke=small)
    elif job == "blind":
        blind(OUT / rest[0])
    elif job == "pack":
        write(json.loads(QUESTIONS.read_text()),
              [r for f in sorted(Path(rest[0]).glob("*.json")) for r in json.loads(f.read_text())])
    else:
        report()
