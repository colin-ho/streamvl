"""Fewer frames, smaller frames or fewer tokens per frame. See modal_runs/modal_sampling.py.

  accuracy  ways of using about half the visual tokens, on the 1,151 questions
  profile   GPU busy and idle time per frame pair, one pair at a time
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.common import (FULL, OUT, VISUAL, answer, by_video, feed, frames_ahead, kept, load,
                            needed, prompt, reference, sampled_frames, save, say, split, unfinished)
from scripts.questions import path, questions
from scripts.streamingbench import pairs
from streamvl.video import latest_samples

SMALL = (480, 256)
SMALL_VISUAL = 120
# 2 fps policies: (frame size, tokens kept per pair, seed). Sampled ones: (fps, add the newest pair).
DENSE = {"all": (FULL, 220, 0), "drop44-s1": (FULL, 124, 1), "drop44-s2": (FULL, 124, 2),
         "480x256": (SMALL, 120, 0)}
SAMPLED = {"1fps": (1, False), "1fps+newest": (1, True), "0.5fps+newest": (.5, True)}
FULL_RUN = ("drop44-s1", "drop44-s2", "480x256", "1fps", "1fps+newest")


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
        s.grid, rows = grid, []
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
        s.grid, rows = grid, []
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
                same = [a["score"] == old[a["id"]]["score"] for a in runs["all"]]
                gap = max(abs(x - y) for a in runs["all"]
                          for l, m in zip(a["letter_logits"], old[a["id"]]["letter_logits"]) for x, y in zip(l, m))
                say("PARITY", v, f"{sum(same)}/{len(same)} same scores, largest logit gap {gap:.3f}")
            del encoded
            torch.cuda.empty_cache()
            say(f"VIDEO {i + 1}/{len(todo)} questions {len(qs)} to {qs[-1]['time']:g}s",
                {n: round(sum(r["score"] for r in runs[n]) / len(qs), 3) for n in names},
                f"last tokens {[runs[n][-1]['tokens'] for n in names]}" if smoke else "")
    say("DONE accuracy", index)


# ---- 2. profile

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
            s.grid = e.grid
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
        accuracy(int(rest[0]), int(rest[1]), OUT / name, small)
