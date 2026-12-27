"""Does dropping visual tokens make a long live stream cheaper to keep up with?

One frame pair per language-model call, as a live stream delivers them. Pairs
are fed back to back, so this measures work per video second, not queueing.
"""
import json
import random
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

VISUAL = 220
KEEP = (220, 165, 124)
VIDEO = "AutoEvalMetaData/44.mp4"  # development split, 1,216 s
QUESTION = "Describe what is happening in the latest frames in one short sentence."
MARKS = (60, 300, 600, 900, 1080)
ASKS = 5


def kept(index, count, seed=0):
    """Sorted token positions to keep. The first pair is whole; budgets are nested."""
    if index == 0 or count == VISUAL:
        return list(range(VISUAL))
    order = list(range(VISUAL))
    random.Random(f"{seed}:{index}").shuffle(order)
    return sorted(order[:count])


def orders(repeats):
    return [KEEP if r % 2 == 0 else KEEP[::-1] for r in range(repeats)]


def summarize(trials):
    """Mean and median ms per pair over the minute ending at each mark, median TTFT, KV in use."""
    out = {}
    for keep in KEEP:
        runs = [t for t in trials if t["keep"] == keep]
        if not runs:
            raise ValueError(f"no trial kept {keep}")
        out[keep] = {
            m: dict(ms=[round(mean(t["pair_ms"][int(m) - 60:int(m)]), 2) for t in runs],
                    median_ms=[round(median(t["pair_ms"][int(m) - 60:int(m)]), 2) for t in runs],
                    ttft=round(median(x for t in runs for x in t["marks"][m]["ttft"]), 1),
                    kv_gib=round(runs[0]["marks"][m]["kv"] / 2**30, 3),
                    tokens=runs[0]["marks"][m]["tokens"])
            for m in runs[0]["marks"]}
    return out


def trial(engine, features, grid, keep, marks):
    import torch
    from streamvl.memory import MemorySession
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    s = MemorySession(engine, fps=2, max_pairs=1)
    s.grid, s.memory_start = grid, 0
    pair_ms, seen = [], {}
    for i, x in enumerate(features):
        torch.cuda.synchronize()
        start = perf_counter()
        mask = None
        if keep != VISUAL:
            mask = torch.zeros(VISUAL, dtype=torch.bool)
            mask[kept(i, keep)] = True
        s._append([s.stamp(i)], [x], keep_visual=mask)
        s.newest = i
        torch.cuda.synchronize()
        pair_ms.append(round((perf_counter() - start) * 1e3, 3))
        if i + 1 in marks:
            asked = [s.ask_memory(QUESTION, 2) for _ in range(ASKS)]
            full = s.state.tensors()[1]
            seen[str(i + 1)] = dict(ttft=[round(a.ttft_ms, 3) for a in asked],
                                    first=[a.token_ids[0] for a in asked],
                                    kv=sum(t.nbytes for t in full), tokens=s.state.length)
    return dict(keep=keep, pair_ms=pair_ms, marks=seen, peak=torch.cuda.max_memory_allocated())


def main(seconds, repeats, out):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    from streamvl.video import stream_pairs
    began = perf_counter()
    say = lambda *a: print(f"[{perf_counter() - began:6.1f}s]", *a, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    source = Path("data/ovo/videos") / VIDEO
    with ThreadPoolExecutor(1) as pool, torch.inference_mode():
        decoding = pool.submit(lambda: list(stream_pairs(source, end=seconds)))
        engine = Engine()
        say("MODEL", torch.cuda.get_device_name(), torch.__version__)
        frames = decoding.result()
        if [i for i, _ in frames] != list(range(seconds)):
            raise ValueError("expected one pair per second")
        say("DECODED", len(frames))
        encoder, features, vision = MemorySession(engine, fps=2, max_pairs=1), [], []
        for _, pair in frames:
            x, stages = encoder._encode_pair(pair)
            features.append(x)
            vision.append(round(sum(stages.values()), 3))
        del frames
        if any(len(x) != VISUAL for x in features):
            raise ValueError("unexpected visual grid")
        say("ENCODED median ms", median(vision))
        marks = [m for m in MARKS if m <= seconds]
        for keep in KEEP:
            trial(engine, features[:30], encoder.grid, keep, [30])
        say("WARM")
        trials = []
        for rep, order in enumerate(orders(repeats)):
            for keep in order:
                t = dict(rep=rep, **trial(engine, features, encoder.grid, keep, marks))
                trials.append(t)
                (out / f"rep{rep}-keep{keep}.json").write_text(json.dumps(t))
                say("TRIAL", rep, keep, "mean ms last minute", round(mean(t["pair_ms"][-60:]), 2))
        report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, video=VIDEO,
                      seconds=seconds, repeats=repeats, vision_ms=vision,
                      summary=summarize(trials), trials=trials)
        (out / "report.json").write_text(json.dumps(report))
        say("COMPLETE", json.dumps(report["summary"]))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
