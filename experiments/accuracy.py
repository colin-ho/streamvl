"""Multiple-choice accuracy with different ways of keeping, dropping and sampling video.

  python experiments/accuracy.py run <out> <arms> <sources> [index workers] [smoke]
  python experiments/accuracy.py collect <out>...   writes results/accuracy.csv and results/prefill.json
  python experiments/accuracy.py similarity <out> <video>:<start>:<end>...
  python experiments/accuracy.py report             prints the post's tables from them

accuracy.csv has the letter the model chose for every question and ordering. Ordering i starts with
option i, so the right letter is A, then the last letter, and backwards from there.

Arms, separated by commas. All but the first two reuse the language model state between questions:
  no-video       the question and choices alone
  no-cache       2 fps, with every frame processed again for each question
  keepN, keepN-sS  2 fps, keeping N of the 220 visual tokens of each pair after the first, at random (seed S)
  cosine         2 fps, dropping tokens over 0.80 similar to the last one kept in that position
  random         2 fps, dropping as many tokens from each pair as cosine does, at random
  480x256        2 fps at a lower resolution, 120 visual tokens per pair
  Rfps           R frames per second
  Rfps+newest    the same, plus the newest pair of the 2 fps grid while a question is answered
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (FULL, LETTERS, OUT, RESULTS, VISUAL, Scorer, Scores, answer, by_video, feed, frames_ahead,
                                keep_masks, load, now, pairs, prompt, rotations, save, say, split)
from experiments.data import path, questions
from streamvl.session import MemorySession
from streamvl.video import latest_samples, stream_pairs

SMALL, SMALL_VISUAL = (480, 256), 120
THRESHOLD = .80
ABOUT = ("id", "source", "video", "time", "kind", "task")


def rate(arm):
    return float(arm.split("fps")[0]) if "fps" in arm else 2


# ---- choosing tokens

def by_similarity(video, at_random):
    """Masks that drop repeated tokens, or as many tokens at random positions."""
    last = None
    digest = hashlib.sha256(f"0:{video}:{THRESHOLD}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)

    def choose(features, wanted):
        nonlocal last
        masks = []
        for pair in wanted:
            x = features[pair]
            drop = (torch.zeros(len(x), dtype=torch.bool, device=x.device) if last is None else
                    F.cosine_similarity(last.float(), x.float(), dim=-1) > THRESHOLD)
            last = x if last is None else torch.where(drop[:, None], last, x)
            mask = ~drop.cpu()
            if at_random and pair:
                dropped = int(drop.sum())
                mask = torch.ones(VISUAL, dtype=torch.bool)
                mask[torch.randperm(VISUAL, generator=rng)[:dropped]] = False
            masks.append(mask)
        return torch.stack(masks) if masks else None
    return choose


def selector(arm, video):
    """A function from (features, wanted pairs) to the tokens to keep, or None for all of them."""
    if arm in ("cosine", "random"):
        return by_similarity(video, arm == "random")
    if arm.startswith("keep"):
        count, _, seed = arm[4:].partition("-s")
        return lambda features, wanted: keep_masks(wanted, int(count), f"{seed or 0}:{video}")
    return lambda features, wanted: None


# ---- running

def cached(engine, scorer, qs, video, arm, frames, top, features, grid):
    """Answer every question about one video from one growing state, timing selection and prefill."""
    fps, choose, newest = rate(arm), selector(arm, video), arm.endswith("+newest")
    torch.cuda.reset_peak_memory_stats()
    began = now()
    s = MemorySession(engine, fps=fps, max_pairs=1)
    s.grid, answers, visual, select, prefill = grid, [], 0, 0., 0.
    for q in qs:
        wanted, start = range(s.newest + 1, pairs(q["time"], fps)), now()
        masks = choose(features, wanted)
        ready = now()
        feed(s, features, wanted, masks)
        select, prefill = select + ready - start, prefill + now() - ready
        visual += sum(len(features[i]) for i in wanted) if masks is None else int(masks.sum())
        late, length = latest_samples(q["time"], 2), s.state.length
        if newest and late[1] / 2 > (2 * s.newest + 1) / fps:
            with s.refreshed(tuple(i / 2 for i in late), frames[[i * int(top / 2) for i in late]], q["time"]):
                row = answer(scorer, s, q)
            if s.state.length != length:
                raise ValueError("the temporary pair leaked")
        else:
            row = answer(scorer, s, q)
        answers.append(dict(row, tokens=length, visual=visual))
    return dict(answers=answers, select=select, prefill=prefill, seconds=now() - began,
                peak=torch.cuda.max_memory_allocated())


def uncached(engine, scorer, q, frames, check):
    """Preprocess, encode and prefill everything again. The orderings of a question share the prefill."""
    n, layout = pairs(q["time"], 2), MemorySession(engine, fps=2, max_pairs=1)
    text = prompt(q, layout.stamp(n - 1))
    first = text + next(rotations(q))[0]
    inputs = engine.preprocess(frames[:2 * n], range(2 * n), 2, first).to("cuda")
    vision, ids = engine.encode_vision(inputs), inputs["input_ids"]
    s = MemorySession(engine, fps=2, max_pairs=1)
    s.grid = layout.grid = tuple(inputs["video_grid_thw"][0, 1:].tolist())
    s.newest = n - 1
    s._append([s.stamp(p) for p in range(n)], list(vision.split(VISUAL)))
    got = scorer.ask(s, q, text)
    if s.state.length + len(s.question_ids(first)[0]) != ids.shape[1]:
        raise ValueError("different prompt length from the processor's")
    row = dict(id=q["id"], tokens=s.state.length, letters=got["letters"], score=got["score"],
               tied="".join("01"[sorted(l)[-1] == sorted(l)[-2]] for l in got["logits"]))
    if check:  # the first ordering as an ordinary request, history and question in one prefill
        layout.pairs = {p: range(VISUAL) for p in range(n)}  # lengths only
        built = layout.build_inputs(first, range(n))
        if not torch.equal(built["input_ids"].cpu(), ids.cpu()):
            raise ValueError("prompt differs from the processor's")
        engine.prefill(built, vision)
        logits = scorer.letter_logits(len(got["logits"][0]))
        row["separate"] = LETTERS[logits.index(max(logits))]
    return row


def encode(engine, frames, stride, count, visual):
    e = MemorySession(engine, fps=2, max_pairs=1)
    features = [e._encode_pair(frames[[2 * k * stride, (2 * k + 1) * stride]])[0] for k in range(count)]
    if any(len(x) != visual for x in features):
        raise ValueError(f"unexpected visual grid {e.grid}")
    return features, e.grid


def run(out, arms, sources, index=0, workers=1, smoke=False):
    items = [q for s in sources for q in questions(s)]
    if sources == ["heldout"]:
        files = {q["source"] + "/" + q["video"]: path(q) for q in items}
        items = [dict(q, id="heldout " + q["id"], video=q["source"] + "/" + q["video"]) for q in items]
    else:
        files = {q["video"]: path(q) for q in items}
    groups = by_video(items)
    slow = .006 if "no-cache" in arms else .0005
    videos = split(groups, lambda qs: sum(20 + q["time"] * (1 + slow * q["time"])
                                          for q in (qs if "no-cache" in arms else qs[-1:])), workers)[index]
    videos = [v for v in videos[:2 if smoke else None] if not (out / f"{v.replace('/', '-')}.json").exists()]
    top = max(2, *map(rate, arms))
    sizes = (FULL, SMALL) if "480x256" in arms else (FULL,)
    jobs = [(files[v], int((latest_samples(groups[v][-1]["time"], 2)[1] + 1) * top / 2), sizes) for v in videos]
    engine = load()
    scorer = Scorer(engine)
    say(len(videos), "videos,", sum(len(groups[v]) for v in videos), "questions")
    with torch.inference_mode():
        for n, (v, (frames, decoded)) in enumerate(zip(videos, frames_ahead(jobs, top)), 1):
            qs, encoded, vision = groups[v], {}, 0
            for arm in arms:
                key = SMALL if arm == "480x256" else rate(arm)
                if arm in ("no-video", "no-cache") or key in encoded:
                    continue
                start, small = now(), key == SMALL
                encoded[key] = encode(engine, frames[SMALL if small else FULL], int(top / rate(arm)),
                                      pairs(qs[-1]["time"], rate(arm)), SMALL_VISUAL if small else VISUAL)
                vision = now() - start if key == 2 else vision
            runs, turn = {}, n % len(arms)  # rotate the order, so no arm always runs first
            for arm in (*arms[turn:], *arms[:turn]):
                if arm == "no-video":
                    blind = MemorySession(engine)
                    runs[arm] = dict(answers=[dict(id=q["id"], tokens=0, **scorer.ask(blind, q, q["question"], blind=True))
                                              for q in qs])
                elif arm == "no-cache":
                    runs[arm] = dict(answers=[
                        uncached(engine, scorer, q, frames[FULL][::int(top / 2)],
                                 smoke or hashlib.sha256(q["id"].encode()).digest()[0] % 4 == 0) for q in qs])
                else:
                    runs[arm] = cached(engine, scorer, qs, v, arm, frames[FULL], top,
                                       *encoded[SMALL if arm == "480x256" else rate(arm)])
                torch.cuda.empty_cache()
            for arm, r in runs.items():  # dropping must change nothing but the number of visual tokens
                for a, b in zip(r["answers"], runs.get("keep220", r)["answers"]):
                    if arm not in ("no-video", "no-cache") and "fps" not in arm and \
                            b["tokens"] - a["tokens"] != b["visual"] - a["visual"]:
                        raise ValueError(f"{arm}: wrong number of tokens at {a['id']}")
            save(out / f"{v.replace('/', '-')}.json",
                 dict(questions=[{k: q[k] for k in ABOUT} | dict(options=1 + len(q["wrong"])) for q in qs],
                      device=torch.cuda.get_device_name(), decode=decoded, vision=vision, runs=runs))
            say(f"VIDEO {n}/{len(videos)} {len(qs)} questions to {qs[-1]['time']:g}s",
                {a: round(sum(x["score"] for x in r["answers"]) / len(qs), 3) for a, r in runs.items()},
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    say("DONE", index)


def similarity(out, clips):
    """Mean cosine between tokens at the same position in consecutive pairs. The scene labels in
    results/similarity.csv were added by hand."""
    session, rows = MemorySession(load(), fps=2, max_pairs=1), []
    with torch.inference_mode():
        for clip in clips:
            (file, start, end), previous = clip.rsplit(":", 2), None
            for second, frames in stream_pairs(file, int(start), int(end)):
                tokens = session._encode_pair(frames)[0].float()
                if previous is not None:
                    rows.append(dict(clip=clip, second=second, cosine=F.cosine_similarity(previous, tokens).mean().item()))
                previous = tokens
    save(out / "similarity.json", rows)


# ---- packing results and reporting

def collect(folders):
    """One row per question, and the total prefill cost of each arm that ran on every video."""
    rows, costs, videos = {}, defaultdict(lambda: defaultdict(float)), defaultdict(set)
    for f in (f for folder in folders for f in sorted(folder.glob("*.json"))):
        r = json.loads(f.read_text())
        for i, q in enumerate(r["questions"]):
            row = rows.setdefault(q["id"], q)
            for arm, got in r["runs"].items():
                a = got["answers"][i]
                row[arm] = a["letters"]
                row.update({f"{arm} {k}": a[k] for k in ("tied", "separate") if k in a})
        for arm, got in r["runs"].items():
            if arm.startswith("keep") or arm in ("cosine", "random"):
                videos[arm].add(f.name)
                c = costs[arm]
                c["visual"] += got["answers"][-1]["visual"]
                c["prefill_s"] += got["select"] + got["prefill"]
                c["pipeline_s"] += r["decode"] + r["vision"] + got["seconds"]
    write(list(rows.values()))
    save(RESULTS / "prefill.json", {a: c for a, c in costs.items() if videos[a] == videos["keep220"]})


def write(rows):
    arms = sorted({k for r in rows for k in r} - {*ABOUT, "options"})
    with (RESULTS / "accuracy.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, [*ABOUT, "options", *arms], restval="", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def report():
    with (RESULTS / "accuracy.csv").open(newline="") as f:
        rows = [dict(r, time=float(r["time"])) for r in csv.DictReader(f)]
    held = Scores([r for r in rows if r["id"].startswith("heldout ")])
    pilot = Scores([r for r in rows if r["source"] == "sb201" and not r["id"].startswith("heldout ")])
    main = Scores([r for r in rows if r["source"] != "sb201" and not r["id"].startswith("heldout ")])
    size = lambda s: f"{len(s.rows)} questions, {len({(r['source'], r['video']) for r in s.rows})} videos"

    print(f"Caching against no caching: {size(main)}")
    turns = [(a, b, t, i) for r in main.rows for i, (a, b, t) in enumerate(zip(r["no-cache"], r["2fps"], r["no-cache tied"]))]
    split = [r for r in main.rows if r["no-cache separate"]]
    differ = [t for a, b, t, _ in turns if a != b]
    print(f"  no-cache {main.mean('no-cache')}, 2fps {main.mean('2fps')}, change {main.change('2fps', 'no-cache')}")
    print(f"  {len(differ)} of {len(turns)} answers differ, {differ.count('1')} of them exact ties without caching")
    print(f"  {sum(r['no-cache separate'] == r['no-cache'][0] for r in split)} of {len(split)} the same as a separate request")

    print(f"\nReducing visual tokens: {size(main)}, change in points against keep220 (95% interval over videos)")
    print("  keep220", main.mean("keep220"))
    for arm in ("keep165", "keep124*", "cosine", "random", "480x256", "1fps", "1fps+newest", "0.5fps", "0.5fps+newest"):
        print(f"  {arm:14} {main.mean(arm)}  {main.change(arm)}")
    print("  cosine - random", main.change("cosine", "random"))
    print("  no video", main.mean("no-video"))

    print("\nToken budgets, one seed")
    costs = json.loads((RESULTS / "prefill.json").read_text())
    every = costs["keep220"]
    for arm in sorted(costs, key=lambda a: -costs[a]["visual"]):
        c = costs[arm]
        print(f"  {arm:8} {main.mean(arm)}  {main.change(arm)}  {1 - c['visual'] / every['visual']:.1%} dropped, "
              f"prefill {every['prefill_s'] / c['prefill_s']:.2f}x, pipeline {every['pipeline_s'] / c['pipeline_s']:.2f}x")

    print("\nBy question type")
    kinds = {"current scene": lambda q: q["kind"] == "current", "earlier event": lambda q: q["kind"] == "recall",
             "reading text": lambda q: q["task"] in ("Text recognition", "Text-Rich Understanding"),
             "spatial understanding": lambda q: q["task"] == "Spatial understanding",
             "over 5 minutes": lambda q: q["time"] > 300}
    for name, keep in kinds.items():
        s = main.where(keep)
        print(f"  {name:22} {len(s.rows):4} {s.mean('keep220')}  keep124* {s.change('keep124*')}  "
              f"1fps+newest {s.change('1fps+newest')}")

    print(f"\nHeld-out videos: {size(held)}\n  keep220 {held.mean('keep220')}")
    for arm in ("keep165*", "keep124"):
        print(f"  {arm:8} {held.mean(arm)}  {held.change(arm)}")

    with (RESULTS / "similarity.csv").open(newline="") as f:
        scenes = defaultdict(list)
        for r in csv.DictReader(f):
            scenes[r["scene"]].append(float(r["cosine"]))
    print("\nMean cosine similarity of consecutive pairs", {k: round(mean(v), 3) for k, v in scenes.items()})

    print(f"\nFrame rate pilot: {size(pilot)}")
    for arm in ("no-video", "0.25fps", "0.5fps", "0.5fps+newest", "1fps", "2fps", "4fps", "8fps"):
        print(f"  {arm:14} {pilot.mean(arm)}")


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "run":
        name, arms, sources, *rest = rest
        small = rest[-1:] == ["smoke"]
        run(OUT / name, arms.split(","), sources.split(","), *map(int, rest[:-1] if small else rest), smoke=small)
    elif job == "similarity":
        similarity(OUT / rest[0], rest[1:])
    elif job == "collect":
        collect([Path(f) for f in rest])
    else:
        report()
