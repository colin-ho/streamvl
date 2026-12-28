"""Shared by the experiments: loading, batching, token dropping, scoring and saving."""
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamvl.video import latest_samples, stream_pairs

OUT = Path("/out")
VISUAL = 220  # visual tokens per frame pair at 640x352
TARGET = 3520  # visual tokens per append on recorded video
FULL = (640, 352)
QUESTION = "Describe what is happening in the latest frames in one short sentence."

began = time.perf_counter()


def say(*a):
    print(f"[{time.perf_counter() - began:7.1f}s]", *a, flush=True)


def save(file, row):
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    part.write_text(json.dumps(row, allow_nan=False) + "\n")
    part.replace(file)


def by_video(items):
    groups = defaultdict(list)
    for q in sorted(items, key=lambda q: q["time"]):
        groups[q["video"]].append(q)
    return dict(groups)


def split(groups, cost, workers):
    """Whole videos, largest first, each to the least loaded worker. Shortest runs first."""
    parts, load_ = [[] for _ in range(workers)], [0] * workers
    for v in sorted(groups, key=lambda v: (-cost(groups[v]), v)):
        i = load_.index(min(load_))
        parts[i].append(v)
        load_[i] += cost(groups[v])
    return [[p[-1], *p[:-1]] for p in parts if p]


def prompt(q, stamp):
    return f"Question time: {q['time']:g} seconds. Latest video pair: {stamp}. {q['question']}"


def unfinished(videos, folder, tag):
    """(file, video) for each video without a saved result, so a stopped run can resume."""
    files = [(folder / f"{tag}-{i:03}.json", v) for i, v in enumerate(videos)]
    return [(f, v) for f, v in files if not f.exists()]


def interval(rows, draws=20000):
    """Mean of d, with a 95% interval from resampling whole videos. rows: (video, d)."""
    groups = defaultdict(list)
    for v, d in rows:
        groups[v].append(d)
    sums, rng = [(sum(g), len(g)) for g in groups.values()], random.Random(0)
    means = []
    for _ in range(draws):
        pick = rng.choices(sums, k=len(sums))
        means.append(sum(s for s, _ in pick) / sum(n for _, n in pick))
    means.sort()
    return [round(100 * x, 2) for x in (mean(d for _, d in rows), means[int(.025 * draws)], means[int(.975 * draws)])]


def reference():
    """{question id: row} of the cached 2 fps scores on the 1,151 questions."""
    with (ROOT / "evals/cached-2fps.jsonl").open() as f:
        return {r["id"]: r for r in map(json.loads, f)}


def kept(index, count, seed=0):
    """Sorted token positions to keep. The first pair is whole; budgets are nested."""
    if index == 0 or count == VISUAL:
        return list(range(VISUAL))
    order = list(range(VISUAL))
    random.Random(f"{seed}:{index}").shuffle(order)
    return sorted(order[:count])


def batches(start, counts, target):
    """Ranges of pairs from `start`, each ending once it holds `target` visual tokens or at the question."""
    if start < 0 or target < 1:
        raise ValueError("invalid batch bounds")
    left = stop = start
    running = 0
    for stop, count in enumerate(counts, start + 1):
        if count < 0:
            raise ValueError("invalid count")
        running += count
        if running >= target:
            yield range(left, stop)
            left, running = stop, 0
    if stop > left:
        yield range(left, stop)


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


def percentile(samples, q):
    return sorted(samples)[round(q * (len(samples) - 1))]


def replay_stats(run, fps=2):
    """Delays in one real-time replay. Lag is the age of the newest frame in memory, every 10 ms."""
    lags, newest, finished = [], -1 / fps, sorted(run["pairs"], key=lambda p: p[2])
    end = finished[-1][0]
    for tick in range(int(end * 100)):
        while finished and finished[0][2] <= tick / 100:
            newest = finished.pop(0)[0]
        lags.append(tick / 100 - newest)
    return dict(ttft_ms=[1e3 * (q["tokens"][0] - q["arrival"]) for q in run["questions"]],
                token_gap_ms=[1e3 * (b - a) for q in run["questions"] for a, b in zip(q["tokens"], q["tokens"][1:])],
                pair_delay_ms=[1e3 * (f - a) for a, _, f in run["pairs"]],
                ingest_ms=[1e3 * (f - s) for _, s, f in run["pairs"]],
                lag_s={"p50": percentile(lags, .5), "p95": percentile(lags, .95), "max": max(lags)},
                answer_s=[q["tokens"][-1] - q["tokens"][0] for q in run["questions"]])


def flash_only(torch):
    """cuDNN rebuilds its attention kernel for every new length, so never let SDPA pick it."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def load(torch):
    from scripts.scoring import Scorer
    from streamvl.engine import Engine
    flash_only(torch)
    engine = Engine()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    if "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("unexpected GPU")
    return engine, Scorer(engine)


def feed(torch, s, features, begin, stop, keep=None, key=""):
    """Append pairs [begin, stop) in batches. `features[i]` is pair i."""
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel
    counts, masks = [len(features[i]) for i in range(begin, stop)], None
    if keep not in (None, VISUAL):
        masks = torch.zeros(stop - begin, VISUAL, dtype=torch.bool)
        for i in range(begin, stop):
            masks[i - begin, kept(i, keep, key)] = True
        counts = masks.sum(1).tolist()
    for ix in batches(begin, counts, target=TARGET):
        with nullcontext() if s.state.length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            s._append([s.stamp(i) for i in ix],
                      [features[i].to("cuda") for i in ix],
                      keep_visual=None if masks is None else masks[ix.start - begin:ix.stop - begin])
        s.newest = ix.stop - 1
    if s.newest + 1 != stop:
        raise ValueError("history does not reach the question")


def answer(scorer, s, q, text):
    got = scorer.ask(s, q, text)
    return dict(id=q["id"], tokens=s.state.length, position=s.state.next_position,
                score=got["score"], chosen=got["chosen"],
                right=[c == q["answer"] for c in got["chosen"]], letter_logits=got["letter_logits"])
