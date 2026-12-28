"""Time to first token, ingestion, memory and captions on one H100. See modal_runs/modal_latency.py.

  curve     TTFT and whole answers after 5 to 60 seconds of video: with no caching and either
            linear-attention kernel, with cached visual embeddings, and with the language model
            state cached too. smoke is a short version of it
  captions  ingestion time, GPU memory and whole captions, for a minute of three clips
            and ten minutes of a longer one
  stall     one single-token attention call at new and repeated KV cache lengths
  starts    TTFT with a minute of video from the file, decoded frames, embeddings or state
  sampling  ingestion and TTFT over 18 minutes at 2 fps, and at 1 fps plus the newest pair

The original code for captions and stall was lost. They are rebuilt here from the settings
saved with the recordings in evals/latency, and haven't been run on a GPU since.
realtime.py times ingestion alongside generation.
"""
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.common import FULL, OUT, QUESTION, flash_only, frames_ahead, load, sampled_frames, save, say
from streamvl.video import latest_samples, load_window, stream_pairs

VIDEOS = ROOT / "data/ovo/videos"
CLIPS = ("135", "201", "309")
LONGER = VIDEOS / "AutoEvalMetaData/44.mp4"
HISTORY = (5, 10, 20, 30, 45, 58, 60)
MODES = ("reference", "fla", "vision", "memory")
CAP = 32  # tokens in an answer; every answer should stop before this
MEMORY_MARKS = (5, 10, 20, 30, 45, 60, 120, 300, 450, 600)
DETAILED = "Describe step by step, in detail, everything the person has done so far."
# (backend, tokens added to the cache). The repeated offsets show which lengths were seen before.
STALL = (("auto", 10), ("flash", 30), ("cudnn", 50), ("flash", 70), ("auto", 70), ("cudnn", 10))


def clip_path(clip):
    found = sorted(VIDEOS.rglob(f"{clip}.mp4"))
    if len(found) != 1:
        raise ValueError(f"{clip}: {found}")
    return found[0]


def orders(repeats):
    """Every mode takes each position in turn."""
    return [[*MODES[r % 4:], *MODES[:r % 4]] for r in range(repeats)]


def timed_pair(session, index, frames):
    start = time.perf_counter()
    stages = session.add_pair(index, frames)
    return dict(total=(time.perf_counter() - start) * 1e3, **stages)


def curve(out, clips=CLIPS, history=HISTORY, repeats=4):
    """Whole answers from every mode at every length, so one run gives TTFT and end-to-end latency."""
    import torch
    from streamvl.engine import Engine, use_linear_attention
    from streamvl.memory import MemorySession
    engine = Engine()
    flash_only(torch)  # or decoding one token can stall, see stall()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)

    def ask(mode, session, file, seconds):
        if mode == "vision":
            return session.ask(QUESTION, 0, seconds, max_new_tokens=CAP)
        if mode == "memory":
            return session.ask_memory(QUESTION, max_new_tokens=CAP, clock=False)
        use_linear_attention(mode)
        try:
            return engine.answer(file, QUESTION, 0, seconds, max_new_tokens=CAP)
        finally:
            use_linear_attention("fla")

    for clip in clips:
        file, session, start = clip_path(clip), MemorySession(engine), 0
        for seconds in history:
            ingest = 0.
            for index, frames in stream_pairs(file, start=start, end=seconds):
                ingest += timed_pair(session, index, frames)["total"]
            for mode in MODES:  # warm up this length
                ask(mode, session, file, seconds)
            rows = []
            for rep, order in enumerate(orders(repeats)):
                for mode in order:
                    r = ask(mode, session, file, seconds)
                    rows.append(dict(rep=rep, mode=mode, ttft=r.ttft_ms, steps=r.step_ms, total=r.ttft_ms + sum(r.step_ms),
                                     ids=r.token_ids, eos=r.token_ids[-1] in engine.stop_ids, text=r.text,
                                     stages=r.stages_ms))
            save(out / "curve" / f"v{clip}_{seconds}.json",
                 dict(video=int(clip), question=QUESTION, start=start, end=seconds, ingest_ms=ingest,
                      history=session.state.length, visual=sum(len(p) for p in session.pairs.values()), rows=rows))
            for m in MODES:
                got = [r for r in rows if r["mode"] == m]
                say(clip, seconds, m, *(f"{k} {median(r[k] for r in got):.0f}" for k in ("ttft", "total")),
                    "tokens", [len(r["ids"]) for r in got], "finished", all(r["eos"] for r in got), got[0]["text"])
            start = seconds


def snapshot(torch, session):
    """Bytes held for one stream. `buffer` is the KV cache's allocation, `kv` the part in use."""
    seen = dict(vision=session.cache_bytes, linear=0, kv=0, buffer=0)
    if hasattr(session, "state"):
        linear, kv = session.state.tensors()
        seen.update(linear=sum(t.nbytes for t in linear), kv=sum(t.nbytes for t in kv),
                    buffer=sum(t.untyped_storage().nbytes() for t in kv))
    return dict(seen, allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated())


def captions(out):
    import torch
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    from streamvl.session import VideoSession
    engine = Engine()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    warm = MemorySession(engine)
    for index, frames in stream_pairs(clip_path(CLIPS[0]), end=4):
        warm.add_pair(index, frames)
    warm.ask(QUESTION, 0, 4, max_new_tokens=4)
    warm.ask_memory(QUESTION, max_new_tokens=4)
    del warm

    def ingest(kind, file, seconds):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base, session, samples, snap = torch.cuda.memory_allocated(), kind(engine), [], {}
        for index, frames in stream_pairs(file, end=seconds):
            samples.append(timed_pair(session, index, frames))
            if index + 1 in MEMORY_MARKS:
                snap[str(index + 1)] = snapshot(torch, session)
        return session, dict(base=base, samples=samples, snap=snap)

    def caption(session, question, cap):
        start = time.perf_counter()
        r = (session.ask_memory(question, max_new_tokens=cap) if isinstance(session, MemorySession) else
             session.ask(question, 0, session.newest + 1, max_new_tokens=cap))
        return dict(q=question, cap=cap, ids=r.token_ids, steps=r.step_ms, ttft=r.ttft_ms,
                    wall=(time.perf_counter() - start) * 1e3, eos=r.token_ids[-1] in engine.stop_ids, text=r.text)

    for clip in CLIPS:
        for kind in (VideoSession, MemorySession):
            session, seen = ingest(kind, clip_path(clip), 60)
            rows = [caption(session, q, cap) for q, cap in [(QUESTION, 32)] * 3 + [(DETAILED, 96)]]
            save(out / "captions" / f"{kind.__name__}{clip}.json", dict(video=int(clip), **seen, rows=rows))
            say(clip, kind.__name__, "ingest", round(mean(s["total"] for s in seen["samples"]), 1),
                "captions", [round(r["wall"]) for r in rows])
            del session
    for kind in (VideoSession, MemorySession):
        _, seen = ingest(kind, LONGER, 600)
        save(out / "captions" / f"long{kind.__name__}.json", seen)
        say("ten minutes", kind.__name__, round(mean(s["total"] for s in seen["samples"]), 1))


def stall(out, history=13758, capacity=16384):
    """The attention call of one decoded token, outside the model, at eight new lengths, twice each."""
    import torch
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention
    backends = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
    make = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    query = make(1, 1, 16, 256).transpose(1, 2)
    keys, values = make(1, 4, capacity, 256), make(1, 4, capacity, 256)
    options = dict(attn_mask=None, dropout_p=0., scale=.0625, is_causal=False, enable_gqa=True)
    say("GPU", torch.cuda.get_device_name(), torch.__version__)

    def call(length):
        torch.cuda.synchronize()
        start = time.perf_counter()
        scaled_dot_product_attention(query, keys[:, :, :length], values[:, :, :length], **options)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1e3

    rows = []
    for kind, offset in STALL:
        with sdpa_kernel(backends[kind]) if kind in backends else nullcontext():
            pairs = [(call(n), call(n)) for n in range(history + offset, history + offset + 8)]
            with torch.profiler.profile() as profile:
                call(history + offset)
        ops = [e.key for e in profile.key_averages() if "attention" in e.key]
        rows.append(dict(kind=kind, offset=offset, new=[a for a, _ in pairs], repeat=[b for _, b in pairs], ops=ops))
        say(kind, offset, "new", round(median(rows[-1]["new"]), 3), "repeat", round(median(rows[-1]["repeat"]), 3), ops)
    save(out / "stall.json", dict(shapes=[list(query.shape), *[[1, 4, history, 256]] * 2],
                                  kwargs=str(options), rows=rows))


def starts(out, repeats=4, seconds=60):
    import torch
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    engine, rows = Engine(), []
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    for clip in CLIPS:
        file = clip_path(clip)
        frames, indices, _ = load_window(file, 0, seconds)
        session = MemorySession(engine, fps=2)
        for k in range(seconds):
            session.add_pair(k, frames[2 * k:2 * k + 2])

        def decoded():
            with torch.inference_mode():
                t0 = time.perf_counter()
                inputs = engine.preprocess(frames, indices, 2, QUESTION)
                t1 = time.perf_counter()
                inputs = inputs.to("cuda")
                gen = engine.generate(inputs, engine.encode_vision(inputs), 16)
            return (gen.first_token_at - t0) * 1e3, {"preprocess": (t1 - t0) * 1e3}, gen.text

        def timed(r):
            return r.ttft_ms, r.stages_ms, r.text

        kinds = {"file": lambda: timed(engine.answer(file, QUESTION, 0, seconds, max_new_tokens=16)),
                 "decoded": decoded,
                 "embeddings": lambda: timed(session.ask(QUESTION, 0, seconds, max_new_tokens=16)),
                 "state": lambda: timed(session.ask_memory(QUESTION, max_new_tokens=16))}
        for kind, call in kinds.items():
            for i in range(-1, repeats):  # the first is a warm-up
                ttft, stages, text = call()
                if i >= 0:
                    rows.append(dict(clip=clip, kind=kind, ttft_ms=ttft, stages_ms=stages, text=text))
            say(clip, kind, [round(r["ttft_ms"]) for r in rows[-repeats:]], text)
        session = None
        torch.cuda.empty_cache()
    save(out / "starts.json", dict(gpu=torch.cuda.get_device_name(), rows=rows))
    for kind in ("file", "decoded", "embeddings", "state"):
        got = [r for r in rows if r["kind"] == kind]
        stages = {k: round(median(r["stages_ms"][k] for r in got), 1) for k in got[0]["stages_ms"]}
        say(f"MEDIAN {kind} {median(r['ttft_ms'] for r in got):.1f} ms", stages)


def sampling(out, seconds=1080):
    """One stream, one pair per call, encoding included. As fast as possible, not paced."""
    import torch
    from streamvl.memory import MemorySession
    marks = [m for m in (60, 600, 1080) if m <= seconds]
    engine, _ = load(torch)
    f = next(frames_ahead([(LONGER, 2 * seconds, (FULL,))]))[FULL]

    def run(fps, stop):
        s = MemorySession(engine, fps=fps, max_pairs=1)
        per, spent, seen = 2 // fps, [], {}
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
                        waits.append(s.ask_memory(QUESTION, 2).ttft_ms)
                    else:
                        late = latest_samples(now, 2)
                        with s.refreshed(tuple(i / 2 for i in late), f[list(late)], now):
                            ready = (time.perf_counter() - start) * 1e3
                            waits.append(ready + s.ask_memory(QUESTION, 2).ttft_ms)
                recent = spent[-(60 // per):]
                seen[now] = dict(ms_per_second=sum(recent) / 60, ms_per_pair=mean(recent),
                                 ttft=median(waits), tokens=s.state.length)
        return seen

    rows = []
    with torch.inference_mode():
        for fps in (2, 1):
            run(fps, 60)
        say("WARM")
        for rep in range(3):
            for fps in (2, 1) if rep % 2 == 0 else (1, 2):
                for mark, r in run(fps, seconds).items():
                    rows.append(dict(rep=rep, fps=fps, mark=mark, **r))
                    say("TIMING", json.dumps({k: round(v, 2) for k, v in rows[-1].items()}))
    save(out / "sampling.json", rows)


if __name__ == "__main__":
    job, name = sys.argv[1:]
    {"curve": curve, "smoke": lambda out: curve(out, CLIPS[:1], (5, 10), 1), "captions": captions, "stall": stall, "starts": starts, "sampling": sampling}[job](OUT / name)
    say("DONE", job)
