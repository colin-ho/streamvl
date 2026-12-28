"""Two comparisons for the write-up. See modal_runs/modal_comparisons.py.

  sparse   LVBench questions with 60 frame pairs, chosen three ways: the latest minute,
           spread over the whole video, or the latest 30 and 30 spread over the rest
  latency  time to first token with a minute of video, from the file, from decoded frames,
           from cached embeddings and from the cached language model state
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.budget import batches
from scripts.compelling import TARGET, answer, load
from scripts.limits import by_video, prompt, save, say, split
from scripts.live_omission import VISUAL
from streamvl.video import load_window, stream_pairs

OUT = Path("/out")
PAIRS = 60


def spread(count, stop):
    """`count` pairs spread evenly over [0, stop), always with the first and the newest."""
    if stop <= count:
        return list(range(stop))
    return [round(i * (stop - 1) / (count - 1)) for i in range(count)]


def choices(stop):
    """The pairs each state is built from, for a question asked `stop` seconds in."""
    half = PAIRS // 2
    recent = list(range(max(0, stop - half), stop))
    return {"minute": list(range(max(0, stop - PAIRS), stop)),
            "spread": spread(PAIRS, stop),
            "mix": spread(half, max(0, stop - half)) + recent}


def runs(wanted, gap=4):
    """Group sorted pairs into (first, stop) ranges, decoding through short gaps."""
    out = []
    for k in sorted(wanted):
        if out and k - out[-1][1] < gap:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1])
    return out


def decode(file, first, stop, wanted):
    got = {k: f for k, f in stream_pairs(file, first, stop) if k in wanted}
    missing = {k for k in wanted if first <= k < stop} - set(got)
    if missing:
        raise ValueError(f"{file}: no pairs {sorted(missing)}")
    return got


def videos_ahead(jobs, workers=12):
    """Yield {pair: frames} per (file, wanted pairs), decoding the next video meanwhile."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        submit = lambda j: [pool.submit(decode, str(j[0]), a, b, {k for k in j[1] if a <= k < b})
                            for a, b in runs(j[1])]
        waiting = [submit(j) for j in jobs[:1]]
        for i in range(len(jobs)):
            if i + 1 < len(jobs):
                waiting.append(submit(jobs[i + 1]))
            yield {k: f for task in waiting.pop(0) for k, f in task.result().items()}


def sparse(index, workers, out, smoke):
    import torch
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from streamvl.memory import MemorySession
    groups = by_video(json.loads((OUT / "questions.json").read_text()))
    if smoke:
        order = sorted(groups, key=lambda v: groups[v][-1]["time"])
        videos = [order[-1], order[len(order) // 2]]
    else:
        videos = split(groups, lambda qs: 5 + 6 * len(qs), workers)[index]
    folder = out / ("sparse-smoke" if smoke else "sparse")
    videos = [v for v in videos if not (folder / f"{v}.json").exists()]
    say(len(videos), "videos,", sum(len(groups[v]) for v in videos), "asks")
    engine, scorer = load(torch)
    encoder = MemorySession(engine, fps=2, max_pairs=1)

    def build(features, pairs):
        s = MemorySession(engine, fps=2, max_pairs=1)
        s.grid, s.memory_start = encoder.grid, pairs[0]
        for part in batches(0, [VISUAL] * len(pairs), target=TARGET):
            ix = [pairs[i] for i in part]
            with nullcontext() if s.state.length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                s._append([s.stamp(k) for k in ix], [features[k].to("cuda") for k in ix])
            s.newest = ix[-1]
        return s

    jobs = [(OUT / "videos" / f"{v}.mp4",
             {k for q in groups[v] for ks in choices(q["time"]).values() for k in ks}) for v in videos]
    with torch.inference_mode():
        waited = time.perf_counter()
        for n, (v, job, frames) in enumerate(zip(videos, jobs, videos_ahead(jobs)), 1):
            t = time.perf_counter()
            if set(frames) != job[1]:
                raise ValueError("wrong pairs decoded")
            if smoke:
                stop = min(600, max(frames) + 1)
                same = [(frames[k] == f).all() for k, f in stream_pairs(job[0], 0, stop) if k in frames]
                say(f"SEEK CHECK {sum(same)} of {len(same)} pairs identical to decoding from the start")
            features = {k: encoder._encode_pair(f)[0].cpu() for k, f in sorted(frames.items())}
            if any(len(x) != VISUAL for x in features.values()):
                raise ValueError("unexpected visual grid")
            encoded, rows = time.perf_counter(), []
            for q in groups[v]:
                for policy, pairs in choices(q["time"]).items():
                    s = build(features, pairs)
                    if s.newest + 1 != q["time"] or len(set(pairs)) != len(pairs):
                        raise ValueError("history does not end at the question")
                    rows.append(dict(answer(scorer, s, q, prompt(q, s.latest_stamp)), video=v, kind=q["kind"],
                                     policy=policy, column=q["column"], asked=q["time"], evidence=q["evidence"],
                                     pairs=len(pairs),
                                     covered=sum(q["evidence"][0] <= k <= q["evidence"][1] for k in pairs)))
            save(folder / f"{v}.json", rows)
            mean = lambda p: sum(r["score"] for r in rows if r["policy"] == p) / len(groups[v])
            say(f"VIDEO {n}/{len(videos)} {v} to {groups[v][-1]['time']}s, {len(groups[v])} asks,",
                *(f"{p} {mean(p):.2f}" for p in ("minute", "spread", "mix")), f"tokens up to {max(r['tokens'] for r in rows)}",
                f"seconds wait {t - waited:.0f} encode {encoded - t:.0f} ask {time.perf_counter() - encoded:.0f}",
                f"pairs {len(frames)}")
            waited = time.perf_counter()
    say("DONE sparse", index)


def latency(out, repeats=4, seconds=60):
    """Same clips, prompt and history as the published latency test, all on one machine."""
    import torch
    from statistics import median
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    question = "Describe what is happening in the latest frames in one short sentence."
    engine, rows = Engine(), []
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    for clip in ("135", "201", "309"):
        found = sorted(Path("/cache/data/ovo/videos").rglob(f"{clip}.mp4"))
        if len(found) != 1:
            raise ValueError(f"{clip}: {found}")
        frames, indices, _ = load_window(found[0], 0, seconds)
        session = MemorySession(engine, fps=2)
        for k in range(seconds):
            session.add_pair(k, frames[2 * k:2 * k + 2])

        def decoded():
            with torch.inference_mode():
                t0 = time.perf_counter()
                inputs = engine.preprocess(frames, indices, 2, question)
                t1 = time.perf_counter()
                inputs = inputs.to("cuda")
                gen = engine.generate(inputs, engine.encode_vision(inputs), 16)
            return (gen.first_token_at - t0) * 1e3, {"preprocess": (t1 - t0) * 1e3}, gen.text

        def timed(r):
            return r.ttft_ms, r.stages_ms, r.text

        kinds = {"file": lambda: timed(engine.answer(found[0], question, 0, seconds, max_new_tokens=16)),
                 "decoded": decoded,
                 "embeddings": lambda: timed(session.ask(question, 0, seconds, max_new_tokens=16)),
                 "state": lambda: timed(session.ask_memory(question, max_new_tokens=16))}
        for kind, call in kinds.items():
            for i in range(-1, repeats):  # the first is a warm-up
                ttft, stages, text = call()
                if i >= 0:
                    rows.append(dict(clip=clip, kind=kind, ttft_ms=ttft, stages_ms=stages, text=text))
            say(clip, kind, [round(r["ttft_ms"]) for r in rows[-repeats:]], text)
        del session
        torch.cuda.empty_cache()
    save(out / "latency.json", dict(gpu=torch.cuda.get_device_name(), rows=rows))
    for kind in ("file", "decoded", "embeddings", "state"):
        got = [r for r in rows if r["kind"] == kind]
        stages = {k: round(median(r["stages_ms"][k] for r in got), 1) for k in got[0]["stages_ms"]}
        say(f"MEDIAN {kind} {median(r['ttft_ms'] for r in got):.1f} ms", stages)
    say("DONE latency")


if __name__ == "__main__":
    job, name, *rest = sys.argv[1:]
    if job == "latency":
        latency(OUT / name)
    else:
        sparse(int(rest[0]), int(rest[1]), OUT / name, rest[-1] == "smoke")
