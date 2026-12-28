"""Three runs for the write-up. See modal_runs/modal_compelling.py.

  accuracy  ways of using about half the visual tokens, on the 1,151 development questions
  history   the same questions with unrelated video in front, up to past 262,144 tokens
  profile   GPU busy and idle time per frame pair, one pair at a time
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.budget import batches
from scripts.limits import by_video, flash_only, prompt, save, say, split, unfinished
from scripts.live_omission import VISUAL, kept
from scripts.questions import path, questions
from scripts.streamingbench import pairs
from streamvl.video import latest_samples, stream_pairs

REF = Path("/cache/results/c008e968008029e27af401e3c5d3703772aa5db7")
OUT = Path("/out")
TARGET = 3520  # visual tokens per append, as in the earlier runs
FULL, SMALL = (640, 352), (480, 256)
SMALL_VISUAL = 120
# 2 fps policies: (frame size, tokens kept per pair, seed). Sampled ones: (fps, add the newest pair).
DENSE = {"all": (FULL, 220, 0), "drop44-s1": (FULL, 124, 1), "drop44-s2": (FULL, 124, 2),
         "480x256": (SMALL, 120, 0)}
SAMPLED = {"1fps": (1, False), "1fps+newest": (1, True), "0.5fps+newest": (.5, True)}
FULL_RUN = ("drop44-s1", "drop44-s2", "480x256", "1fps", "1fps+newest")

LEVELS = (0, 600, 1020, 1860)  # seconds of unrelated video before each clip
SHORT = 60  # only questions with under this much history of their own
UNRELATED = (("53", "181", "30"), ("89", "145", "31"))
EXTENDED = 1_000_000  # the model card's ceiling is 1,010,000
KEEPS = (220, 124)


def decode(file, count, size, out):
    """Save the first `count` frames of the 2 fps grid at `size`. Runs in its own process."""
    import numpy as np
    source = stream_pairs(file, fps=2, width=size[0], height=size[1])
    got = [f for _, (_, f) in zip(range(math.ceil(count / 2)), source)]
    source.close()
    if len(got) * 2 < count:
        raise ValueError(f"{file} ends before frame {count}")
    np.save(out, np.concatenate(got))


def frames_ahead(jobs, workers=3, ahead=2):
    """Yield {size: frames} per job (file, count, sizes), decoding the next jobs meanwhile."""
    import os
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import numpy as np
    with tempfile.TemporaryDirectory(dir="/tmp") as folder, \
            ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        waiting = {}
        for i in range(len(jobs)):
            for j in range(i, min(i + 1 + ahead, len(jobs))):
                if j not in waiting:
                    file, count, sizes = jobs[j]
                    waiting[j] = {s: (pool.submit(decode, str(file), count, s, f"{folder}/{j}-{s[0]}.npy"),
                                      f"{folder}/{j}-{s[0]}.npy") for s in sizes}
            out = {}
            for s, (task, name) in waiting.pop(i).items():
                task.result()
                out[s] = np.load(name)
                os.unlink(name)
            yield out


def needed(at):
    """Frames of the 2 fps grid a question at `at` may use, counting the newest sample."""
    return latest_samples(at, 2)[1] + 1


def sampled_frames(pair, fps):
    """Indices on the 2 fps grid of one frame pair sampled at a slower rate."""
    step = int(2 / fps)
    return [2 * pair * step, (2 * pair + 1) * step]


def load(torch):
    from accuracy import Scorer
    from streamvl.engine import Engine
    flash_only(torch)
    engine = Engine()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    if "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("unexpected GPU")
    return engine, Scorer(engine)


def feed(torch, s, features, begin, stop, keep=None, key="", offset=0):
    """Append pairs [begin, stop) in batches. `features[i]` is pair offset + i."""
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel
    counts, masks = [len(features[i]) for i in range(begin, stop)], None
    if keep not in (None, VISUAL):
        masks = torch.zeros(stop - begin, VISUAL, dtype=torch.bool)
        for i in range(begin, stop):
            masks[i - begin, kept(offset + i, keep, key)] = True
        counts = masks.sum(1).tolist()
    for ix in batches(begin, counts, target=TARGET):
        with nullcontext() if s.state.length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            s._append([s.stamp(offset + i) for i in ix],
                      [features[i].to("cuda") for i in ix],
                      keep_visual=None if masks is None else masks[ix.start - begin:ix.stop - begin])
        s.newest = offset + ix.stop - 1
    if s.newest + 1 != offset + stop:
        raise ValueError("history does not reach the question")


def answer(scorer, s, q, text):
    got = scorer.ask(s, q, text)
    return dict(id=q["id"], tokens=s.state.length, position=s.state.next_position,
                score=got["score"], chosen=got["chosen"],
                right=[c == q["answer"] for c in got["chosen"]], letter_logits=got["letter_logits"])


def reference():
    return {r["id"]: r for s in ("sb101", "ovo")
            for r in map(json.loads, (REF / f"baseline-{s}.jsonl").open())}


# ---- 1. accuracy

def accuracy(index, workers, out, smoke):
    import torch
    from streamvl.memory import MemorySession
    items = questions("sb101") + questions("ovo")
    old = reference()
    if len(items) != 1151 or {q["id"] for q in items} != set(old):
        raise ValueError("questions differ from the reference")
    groups = by_video(items)
    names = (*DENSE, *SAMPLED) if smoke else FULL_RUN
    videos = (["101", "AutoEvalMetaData/247.mp4"] if smoke else
              split(groups, lambda qs: 20 + qs[-1]["time"] * (1 + .0005 * qs[-1]["time"]) + 2 * len(qs),
                    workers)[index])
    todo = unfinished(videos, out / "accuracy", f"{'smoke-' if smoke else ''}{index}")
    jobs = [(path(groups[v][0]), needed(groups[v][-1]["time"]), (FULL, SMALL)) for _, v in todo]
    engine, scorer = load(torch)
    say(len(todo), "of", len(videos), "videos", sum(len(groups[v]) for v in videos), "questions")

    def dense(qs, features, grid, keep, seed):
        s = MemorySession(engine, fps=2, max_pairs=1)
        s.grid, s.memory_start, rows = grid, 0, []
        for q in qs:
            stop = pairs(q["time"], 2)
            feed(torch, s, features, s.newest + 1, stop, keep if len(features[0]) == VISUAL else None,
                 f"{seed}:{q['video']}")
            rows.append(answer(scorer, s, q, prompt(q, s.latest_stamp)))
            full, size = old[q["id"]]["history_tokens"], len(features[0])
            want = full - (VISUAL - size) * stop if size != VISUAL else full - (VISUAL - keep) * (stop - 1)
            if s.state.length != want:
                raise ValueError(f"{q['id']}: {s.state.length} tokens, expected {want}")
        return rows

    def sampled(qs, frames, features, grid, fps, newest):
        s = MemorySession(engine, fps=fps, max_pairs=1)
        s.grid, s.memory_start, rows = grid, 0, []
        for q in qs:
            feed(torch, s, features, s.newest + 1, pairs(q["time"], fps))
            last, late = (2 * s.newest + 1) / fps, latest_samples(q["time"], 2)
            if not newest or late[1] / 2 <= last:
                row = answer(scorer, s, q, prompt(q, s.latest_stamp))
            else:
                before = s.state.length
                with s.refreshed(tuple(i / 2 for i in late), frames[list(late)], q["time"]):
                    row = answer(scorer, s, q, prompt(q, s.latest_stamp))
                if s.state.length != before:
                    raise ValueError("the temporary pair leaked")
            rows.append(dict(row, pairs=s.newest + 1))
        return rows

    with torch.inference_mode():
        for i, ((file, v), frames) in enumerate(zip(todo, frames_ahead(jobs))):
            qs, big = groups[v], frames[FULL]
            encoded, runs = {}, {}
            for size, visual in ((FULL, VISUAL), (SMALL, SMALL_VISUAL)):
                e = MemorySession(engine, fps=2, max_pairs=1)
                n = pairs(qs[-1]["time"], 2)
                encoded[size] = [e._encode_pair(frames[size][2 * k:2 * k + 2])[0] for k in range(n)], e.grid
                if any(len(x) != visual for x in encoded[size][0]):
                    raise ValueError(f"unexpected visual grid {e.grid}")
            for fps in sorted({SAMPLED[n][0] for n in names if n in SAMPLED}):
                e = MemorySession(engine, fps=fps, max_pairs=1)
                encoded[fps] = [e._encode_pair(big[sampled_frames(k, fps)])[0]
                                for k in range(pairs(qs[-1]["time"], fps))], e.grid
            for name in names:
                if name in DENSE:
                    size, keep, seed = DENSE[name]
                    runs[name] = dense(qs, *encoded[size], keep, seed)
                else:
                    fps, newest = SAMPLED[name]
                    runs[name] = sampled(qs, big, *encoded[fps], fps, newest)
            save(file, dict(video=v, questions=[{k: q[k] for k in ("id", "source", "video", "time", "kind", "task")}
                                                for q in qs], runs=runs))
            if smoke:
                same = [a["chosen"] == old[a["id"]]["chosen"] for a in runs["all"]]
                gap = max(abs(x - y) for a in runs["all"]
                          for l, m in zip(a["letter_logits"], old[a["id"]]["letter_logits"]) for x, y in zip(l, m))
                say("PARITY", v, f"{sum(same)}/{len(same)} same choices, largest logit gap {gap:.3f}")
            del encoded
            torch.cuda.empty_cache()
            say(f"VIDEO {i + 1}/{len(todo)} questions {len(qs)} to {qs[-1]['time']:g}s",
                {n: round(sum(r["score"] for r in runs[n]) / len(qs), 3) for n in names},
                f"last tokens {[runs[n][-1]['tokens'] for n in names]}" if smoke else "")
    say("DONE accuracy", index)


# ---- 2. long histories

def history(index, workers, out, smoke):
    """Workers differ in the unrelated video and in which clips they ask about."""
    import torch
    from streamvl.memory import MemorySession
    items = [q for q in questions("sb101") + questions("ovo") if q["time"] < SHORT]
    old = reference()
    if len(items) != 222:
        raise ValueError(f"{len(items)} short questions")
    groups = by_video(items)
    clips = sorted(groups)[index::workers]
    if smoke:
        clips = clips[:3]
    lead = [f"AutoEvalMetaData/{n}.mp4" for n in UNRELATED[index]]
    if set(lead) & set(groups):
        raise ValueError("unrelated video is also asked about")
    ends = {q["video"]: int(max(p["time"] for p in old.values() if p["video"] == q["video"]))
            for q in old.values() if q["video"] in lead}
    engine, scorer = load(torch)
    jobs = [(ROOT / "data/ovo/videos" / v, 2 * ends[v], (FULL,)) for v in lead]
    jobs += [(path(groups[v][0]), 2 * pairs(groups[v][-1]["time"], 2), (FULL,)) for v in clips]
    encoder, encoded = MemorySession(engine, fps=2, max_pairs=1), []
    with torch.inference_mode():
        for frames in frames_ahead(jobs):
            f = frames[FULL]
            encoded.append([encoder._encode_pair(f[2 * k:2 * k + 2])[0].cpu() for k in range(len(f) // 2)])
        before = [x for part in encoded[:len(lead)] for x in part][:max(LEVELS)]
        clip = dict(zip(clips, encoded[len(lead):], strict=True))
        if len(before) != max(LEVELS) or any(len(x) != VISUAL for part in encoded for x in part):
            raise ValueError("not enough unrelated video, or unexpected visual grid")
        say("ENCODED", len(before), "unrelated pairs,", len(clips), "clips")

        def session():
            s = MemorySession(engine, fps=2, max_pairs=1)
            s.grid, s.memory_start, s.max_tokens = encoder.grid, 0, EXTENDED
            for l in s.state._split_layers()[1]:
                l.max_length = EXTENDED  # lift the native 262,144-token cap
            return s

        for keep in KEEPS:
            s = session()
            for level in LEVELS:
                start = time.perf_counter()
                if level:
                    feed(torch, s, before, s.newest + 1, level, keep, f"0:unrelated{index}")
                snap, at = (s.state.save(), s.state.next_position) if level else (None, 0)
                built, rows = time.perf_counter() - start, []
                for v in clips:
                    c = s if level else session()
                    done = 0
                    for q in groups[v]:
                        stop = pairs(q["time"], 2)
                        feed(torch, c, clip[v], done, stop, keep, f"0:{v}", offset=level)
                        done = stop
                        late = dict(q, time=q["time"] + level)
                        rows.append(dict(answer(scorer, c, q, prompt(late, c.latest_stamp)), video=v,
                                         kind=q["kind"], task=q["task"], time=q["time"]))
                    if level:
                        s.state.restore(snap)
                        s.newest = level - 1
                        if s.state.next_position != at:
                            raise ValueError("the clip leaked into the next one")
                save(out / f"history/{'smoke-' if smoke else ''}{index}-{keep}-{level}.json",
                     dict(keep=keep, level=level, unrelated=lead, prefix_tokens=s.state.length, rows=rows))
                say(f"LEVEL keep {keep} after {level}s", len(rows), "questions",
                    f"score {sum(r['score'] for r in rows) / len(rows):.4f}",
                    f"prefix {s.state.length} tokens, position {s.state.next_position},",
                    f"most {max(r['tokens'] for r in rows)}, build {built:.0f}s,",
                    f"total {time.perf_counter() - start:.0f}s,",
                    f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                if smoke and keep == VISUAL and level == 0:
                    say("PARITY", sum(r["chosen"] == old[r["id"]]["chosen"] for r in rows), "of", len(rows))
            del s, snap
            torch.cuda.empty_cache()
    say("DONE history", index)


# ---- 3. profile

def union(spans):
    """Total length covered by possibly overlapping (start, end) spans."""
    total, reach = 0, float("-inf")
    for a, b in sorted(spans):
        total += max(0, b - max(a, reach))
        reach = max(reach, b)
    return total


def profile(out, smoke):
    import tempfile
    from statistics import mean, median
    import torch
    from streamvl.memory import MemorySession
    marks, sizes, count = (60, 120) if smoke else (60, 600), (220, 124, 22), 20
    engine, _ = load(torch)
    file = ROOT / "data/ovo/videos/AutoEvalMetaData/44.mp4"
    frames = next(frames_ahead([(file, 2 * (marks[-1] + 2 * count + 5), (FULL,))]))[FULL]
    e = MemorySession(engine, fps=2, max_pairs=1)
    with torch.inference_mode():
        features = [e._encode_pair(frames[2 * k:2 * k + 2])[0] for k in range(len(frames) // 2)]

        def one(s, i, keep):
            m = torch.zeros(VISUAL, dtype=torch.bool)
            m[kept(i, keep)] = True
            torch.cuda.synchronize()
            start = time.perf_counter()
            s._append([s.stamp(i)], [features[i]], keep_visual=None if keep == VISUAL else m)
            submitted = time.perf_counter()
            torch.cuda.synchronize()
            s.newest = i
            return (time.perf_counter() - start) * 1e3, (submitted - start) * 1e3

        def run(keep, mark):
            s = MemorySession(engine, fps=2, max_pairs=1)
            s.grid, s.memory_start = e.grid, 0
            feed(torch, s, features, 0, mark, keep)
            for i in range(mark, mark + 5):
                one(s, i, keep)
            plain = [one(s, i, keep) for i in range(mark + 5, mark + 5 + count)]
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                traced = [one(s, i, keep) for i in range(mark + 5 + count, mark + 5 + 2 * count)]
            with tempfile.NamedTemporaryFile(suffix=".json") as f:
                prof.export_chrome_trace(f.name)
                events = json.load(open(f.name))["traceEvents"]
            gpu = [x for x in events if x.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
            names = {}
            for x in gpu:
                n = names.setdefault(x["name"][:90], [0, 0])
                n[0] += 1
                n[1] += x["dur"] / 1e3 / count
            busy = union([(x["ts"], x["ts"] + x["dur"]) for x in gpu]) / 1e3 / count
            wall = median(a for a, _ in plain)
            return dict(keep=keep, mark=mark, wall_ms=wall, wall_mean=mean(a for a, _ in plain),
                        submit_ms=median(b for _, b in plain), gpu_busy_ms=busy, idle_ms=wall - busy,
                        profiled_wall_ms=median(a for a, _ in traced), kernels=len(gpu) / count,
                        tokens=s.state.length, plain=plain,
                        top=sorted(([k, *v] for k, v in names.items()), key=lambda x: -x[2])[:15])
        run(124, 30)
        say("WARM")
        rows = []
        for rep in range(1 if smoke else 2):
            for mark in marks:
                for keep in sizes if rep % 2 == 0 else sizes[::-1]:
                    r = dict(rep=rep, **run(keep, mark))
                    rows.append(r)
                    say("PROFILE", json.dumps({k: v if not isinstance(v, float) else round(v, 2)
                                               for k, v in r.items() if k not in ("plain", "top")}))
        save(out / f"profile/{'smoke' if smoke else 'full'}.json", rows)
        say("TOP", json.dumps([[n, c, round(ms, 2)] for n, c, ms in rows[0]["top"][:8]]))
    say("DONE profile")


if __name__ == "__main__":
    job, name, *rest = sys.argv[1:]
    small = rest[-1:] == ["smoke"]
    if job == "profile":
        profile(OUT / name, small)
    else:
        {"accuracy": accuracy, "history": history}[job](int(rest[0]), int(rest[1]), OUT / name, small)
