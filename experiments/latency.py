"""How long an answer takes with nothing cached, embeddings cached, and language model state cached.

  python experiments/latency.py {curve,ingest,stall} <out> [smoke]
  python experiments/latency.py pack <out>...   writes results/latency.json
  python experiments/latency.py report          prints the post's numbers from it

  curve   TTFT and whole answers with 5 to 60 seconds of video, on three clips
  ingest  what each second of video costs to take in, and the memory it holds, for up to ten minutes
  stall   cuDNN attention on one new token, outside the model
"""
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean, median

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import CLIPS, LONGER, OUT, QUESTION, RESULTS, clip_path, load, now, pack, recorded, save, say
from streamvl.engine import use_linear_attention
from streamvl.session import MemorySession, VideoSession
from streamvl.video import stream_pairs

HISTORY = (5, 10, 20, 30, 45, 58, 60)
# The post's baseline is `fla`. `reference` is the same without the Flash Linear Attention kernels.
MODES = ("reference", "fla", "vision", "memory")
CAP = 32  # tokens in an answer; every answer should stop before this
MARKS = (5, 10, 20, 30, 45, 60, 120, 300, 450, 600)
# (backend, tokens added to the cache). The repeated offsets show which lengths were seen before.
STALL = (("auto", 10), ("flash", 30), ("cudnn", 50), ("flash", 70), ("auto", 70), ("cudnn", 10))


def timed_pair(session, index, frames):
    start = time.perf_counter()
    stages = session.add_pair(index, frames)
    return dict(total=(time.perf_counter() - start) * 1e3, **stages)


def curve(out, smoke):
    clips, history, repeats = (CLIPS[:1], (5, 10), 1) if smoke else (CLIPS, HISTORY, 4)
    engine = load()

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
            for index, frames in stream_pairs(file, start=start, end=seconds):
                session.add_pair(index, frames)
            for mode in MODES:  # warm up this length
                ask(mode, session, file, seconds)
            rows = []
            for rep in range(repeats):
                for mode in (*MODES[rep % 4:], *MODES[:rep % 4]):  # every mode takes each position in turn
                    r = ask(mode, session, file, seconds)
                    rows.append(dict(rep=rep, mode=mode, ttft=r.ttft_ms, total=r.ttft_ms + sum(r.step_ms),
                                     tokens=len(r.token_ids), finished=r.token_ids[-1] in engine.stop_ids,
                                     text=r.text, stages=r.stages_ms))
            save(out / "curve" / f"{clip}-{seconds}.json", dict(seconds=seconds, rows=rows))
            for m in MODES:
                got = [r for r in rows if r["mode"] == m]
                say(clip, seconds, m, *(f"{k} {median(r[k] for r in got):.0f}" for k in ("ttft", "total")),
                    "tokens", [r["tokens"] for r in got], got[0]["text"])
            start = seconds


def held(session):
    """Bytes held for one stream. `buffer` is the KV cache's allocation, `kv` the part in use."""
    seen = dict(vision=session.cache_bytes, linear=0, kv=0, buffer=0)
    if isinstance(session, MemorySession):
        linear, kv = session.state.tensors()
        seen.update(linear=sum(t.nbytes for t in linear), kv=sum(t.nbytes for t in kv),
                    buffer=sum(t.untyped_storage().nbytes() for t in kv))
    return dict(seen, tokens=session.state.length if isinstance(session, MemorySession) else 0)


def ingest(out, smoke):
    engine = load(flash=False)
    warm = MemorySession(engine)
    for index, frames in stream_pairs(clip_path(CLIPS[0]), end=4):
        warm.add_pair(index, frames)
    warm.ask(QUESTION, 0, 4, max_new_tokens=4)
    warm.ask_memory(QUESTION, max_new_tokens=4)
    del warm
    for name, file, seconds in ((CLIPS[0], clip_path(CLIPS[0]), 10),) if smoke else (
            *((c, clip_path(c), 60) for c in CLIPS), ("long", LONGER, 600)):
        for kind, cached in ((VideoSession, "embeddings"), (MemorySession, "state")):
            torch.cuda.empty_cache()
            session, ms, memory = kind(engine), [], {}
            for index, frames in stream_pairs(file, end=seconds):
                ms.append(timed_pair(session, index, frames)["total"])
                if index + 1 in MARKS:
                    memory[str(index + 1)] = held(session)
            save(out / "ingest" / f"{name}-{cached}.json", dict(pair_ms=ms, memory=memory))
            say(name, cached, "ms per pair", round(mean(ms), 1))


def stall(out, smoke, history=13758, capacity=16384):
    """The attention call of one decoded token at eight new lengths, twice each."""
    backends = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
    make = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    query = make(1, 1, 16, 256).transpose(1, 2)
    keys, values = make(1, 4, capacity, 256), make(1, 4, capacity, 256)

    def call(length):
        start = now()
        scaled_dot_product_attention(query, keys[:, :, :length], values[:, :, :length], scale=.0625, enable_gqa=True)
        return (now() - start) * 1e3

    rows = []
    for kind, offset in STALL:
        with sdpa_kernel(backends[kind]) if kind in backends else nullcontext():
            got = [(call(n), call(n)) for n in range(history + offset, history + offset + 8)]
        rows.append(dict(kind=kind, offset=offset, new=[a for a, _ in got], repeat=[b for _, b in got]))
        say(kind, offset, *(f"{k} {median(rows[-1][k]):.3f}" for k in ("new", "repeat")))
    save(out / "stall.json", rows)


# ---- report

def by_length(data):
    """{seconds: {mode: (median TTFT, median whole answer)}} over every ask. A live stream decodes each frame
    once, as it arrives, so decoding, the first stage of the modes that read the file, is taken out."""
    asks = {}
    for name, run in data.items():
        for r in run["rows"] if name.startswith("curve/") else ():
            decode = r["stages"].get("decode_video", 0)
            asks.setdefault(run["seconds"], {}).setdefault(r["mode"], []).append((r["ttft"] - decode, r["total"] - decode))
    return {s: {m: tuple(median(x[i] for x in got) for i in (0, 1)) for m, got in modes.items()}
            for s, modes in sorted(asks.items())}


def report(data):
    lengths = by_length(data)
    print("Median ms to the first token, and to the complete answer\n" + " " * 9 + "".join(f"{m:>18}" for m in MODES))
    for seconds, got in lengths.items():
        print(f"{seconds:6} s ", *(f"{got[m][0]:8.0f} {got[m][1]:8.0f}" for m in MODES))
    minute = lengths[60]
    for m in ("vision", "memory"):
        print(f"  {m} against fla at 60 s:", *(f"{minute['fla'][i] / minute[m][i]:.1f}x" for i in (0, 1)))

    stages = [r["stages"] for n, run in data.items() if n.startswith("curve/") and run["seconds"] == 60
              for r in run["rows"] if r["mode"] == "fla"]
    print("\nWhere the baseline's time goes at 60 s, median ms")
    print(" ", {k: round(median(s[k] for s in stages), 1) for k in stages[0] if k != "decode_video"})

    print("\nIngestion, mean ms per second of video, and MiB held")
    for cached in ("embeddings", "state"):
        short = [x for c in CLIPS for x in data[f"ingest/{c}-{cached}"]["pair_ms"]]
        long = data[f"ingest/long-{cached}"]
        print(f"  {cached}: first minute {mean(short):.1f}, ten minutes {mean(long['pair_ms']):.1f}")
        for s in ("60", "600"):
            print(f"    {s} s", {k: round(v / 2**20, 1) for k, v in long["memory"][s].items() if k != "tokens"})

    print("\nOne attention call, median ms at a new length and repeated")
    seen = set()
    for r in data["stall"]:  # a backend's first run is the one whose lengths were all new
        if r["kind"] not in seen:
            print(f"  {r['kind']}: {median(r['new']):.3f}, {median(r['repeat']):.3f}")
        seen.add(r["kind"])


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "report":
        report(recorded(RESULTS / "latency.json"))
    elif job == "pack":
        pack("latency.json", rest)
    else:
        with torch.inference_mode():
            {"curve": curve, "ingest": ingest, "stall": stall}[job](OUT / rest[0], rest[1:] == ["smoke"])
        say("DONE", job)
