"""How many live streams one H100 keeps up with, after each optimization.

  python experiments/streams.py run <out> [smoke] [<step>...]    every step, or only these, which must begin with baseline
  python experiments/streams.py pack <out>...                    writes results/streams.json, one machine per folder
  python experiments/streams.py report                           prints the post's numbers from it

Every stream plays its own LVBench video in real time, at 2 frames per second with 124 of 220 visual tokens kept, and gets a
question every 15 seconds. Any number of streams has ages spread over 0 to 18 minutes, and a stream's video up to its age
is in its state before the test starts.

Each step adds one optimization to those before it. A number of streams counts if two of at most three one-minute tries pass:
every second of video has to finish within a second of arriving, and latency has to stay within 10 ms of the baseline's.
At the baseline's most streams, every step also has to answer, and its states are compared bit for bit with an earlier step's.

It needs FlashAttention 3, which modal_app.py installs, and the videos that `lvbench.py fetch` and `select` prepare.
"""
import gc
import json
import os
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from experiments.common import OUT, RESULTS, VISUAL, feed, keep_masks, load, recorded, save, say
from experiments.live import LATEST, events
from experiments.lvbench import QUESTIONS, VIDEOS
from streamvl.engine import LONG_HISTORY, GrowingLayer, long_history_attention
from streamvl.fused import FusedLayers
from streamvl.graphs import GraphSession, LanguageGraphs, VisionGraph
from streamvl.kv_cache import FlashAttention3, Float8Layer, VirtualLayer, VirtualMemory
from streamvl.session import MemorySession
from streamvl.video import stream_pairs

STEPS = {
    "flash3": "FlashAttention 3",
    "gpu_preprocess": "GPU preprocessing",
    "graphs": "CUDA graphs",
    "virtual_memory": "Virtual memory",
    "float8": "8-bit KV cache",
    "library_kernels": "flash-linear-attention's kernels for video",
    "kernels": "New kernels for questions",
    "batch": "Batching across streams",
}
NAMES = {"baseline": "The earlier post's code", "group": "The earlier post's code, every 4 seconds", **{k: f"+ {v}" for k, v in STEPS.items()}}
PARTS_OF = {k: tuple(STEPS)[:i + 1] for i, k in enumerate(STEPS)} | {"baseline": (), "group": ("group",)}
ROUNDS_DIFFERENTLY = ("baseline", "flash3", "float8", "library_kernels", "kernels", "batch")  # the other optimizations compute the same bits
LIMITED = ("ttft_p50", "ttft_p95", "answer_p50", "answer_p95")

MOST, SECONDS, OLDEST = 56, 60, 1080  # streams to prepare, seconds per try, greatest age
KEEP = 124                            # visual tokens kept per second of video
TOKENS = 15 + KEEP                    # of a second of video with its timestamp, at most
NOISE = 10                            # ms over the baseline's latency that still pass
ROOM = 3 * 2**29                      # bytes that encoding and questions need besides the streams
WORDS = 16                            # tokens per answer
GROUP = 4                             # seconds of video per call in `group`
FEWEST, TOGETHER = 3, 8               # streams in one pass in `batch`
PRICE = 4.29                          # Modal's for an hour of H100, in dollars


def age(i):
    """Seconds of video that stream i starts with. The golden ratio spreads any number of them evenly."""
    return int(OLDEST * ((.5 + i * .6180339887) % 1))


class Pipeline:
    """The model with the optimizations of one step switched on."""

    def __init__(self, engine, grid, longest):
        """`longest` is the most seconds a stream can have, which decides the timestamps that graphs are captured for."""
        self.engine, self.grid, self.longest = engine, tuple(grid), longest
        self.core = engine.model.model.language_model
        self.on, self.graphs, self.fused, self.flash3 = (), None, None, None

    @torch.inference_mode()
    def switch(self, step):
        self.on = PARTS_OF[step]
        if self.graphs:
            self.graphs.remove()
            self.graphs = None
        if "flash3" in self.on:
            self.flash3 = self.flash3 or FlashAttention3()
        ALL_ATTENTION_FUNCTIONS.register(LONG_HISTORY, self.flash3 if "flash3" in self.on else long_history_attention)
        if "float8" in self.on and not self.fused:
            self.fused = FusedLayers(self.core, LONG_HISTORY)
            Float8Layer.kernels = self.fused.kernels
        if self.fused:
            self.fused.uninstall()
        gc.collect()
        torch.cuda.empty_cache()
        if "graphs" in self.on:
            self._capture()
        if "kernels" in self.on:
            self.fused.install()

    def _capture(self):
        """Graphs for every number of tokens that a second of video can have, and for a decode step."""
        self.graphs = LanguageGraphs(self.core)
        s = self.session()
        tokens = {len(s._encode_text(s.pair_text(s.stamp(k)))) - VISUAL + KEEP for k in range(1, self.longest)}
        weight = self.core.layers[0].input_layernorm.weight
        s._append([s.stamp(0)], [torch.randn(VISUAL, len(weight), dtype=weight.dtype, device=weight.device)])
        for counts, library in ((sorted(tokens), "library_kernels" in self.on), ([1], False)):
            if library or "kernels" in self.on:
                self.fused.install(library)
            self.graphs.capture(s.state.cache, counts)
            if self.fused:
                self.fused.uninstall()
        self.graphs.fused = self.fused if "batch" in self.on else None
        release(s)
        torch.cuda.empty_cache()

    def session(self):
        s = (GraphSession(self.engine, self.graphs, fps=2, max_pairs=1) if self.graphs else MemorySession(self.engine, fps=2, max_pairs=1))
        s.grid, layers = self.grid, s.state.cache.layers
        if "virtual_memory" in self.on:
            new = Float8Layer if "float8" in self.on else VirtualLayer
            layers[:] = [new(l.max_length) if isinstance(l, GrowingLayer) else l for l in layers]
        return s

    def without_graphs(self):
        """Run everything in this block without graphs, whatever its number of tokens."""
        return self.graphs.paused() if self.graphs else nullcontext()


def kv_layers(s):
    return [(i, l) for i, l in enumerate(s.state.cache.layers) if isinstance(l, GrowingLayer)]


def release(s):
    """Unmap a stream's virtual memory. Python frees the rest."""
    torch.cuda.synchronize()
    for _, layer in kv_layers(s):
        if isinstance(layer, VirtualLayer):
            layer.free()


def buffer_length(tokens):
    """Tokens that a GrowingLayer has room for at this length. It doubles from 4,096."""
    room = 4096
    while room < tokens:
        room *= 2
    return room


def buffer_bytes(layer, tokens):
    token = layer.keys[0, :, 0].nbytes  # the values take as much
    if isinstance(layer, VirtualLayer):
        return 2 * -(-tokens * token // VirtualMemory.page) * VirtualMemory.page
    return 2 * min(layer.max_length, buffer_length(tokens)) * token


def resized(layer, tokens):
    """The first tokens of a GrowingLayer in a new one, with the room it would have had at that length."""
    new = GrowingLayer(layer.max_length, min(layer.max_length, buffer_length(tokens)))
    new.update(layer.keys[..., :tokens, :], layer.values[..., :tokens, :])
    return new


class Streams(Pipeline):
    def __init__(self, engine, grid, videos, folder):
        super().__init__(engine, grid, OLDEST + SECONDS)
        self.videos, self.folder = videos, folder
        self.live = [np.load(folder / f"{i}-live.npy", mmap_mode="r") for i in range(len(videos))]
        self.open, self.starts = {}, {}  # by stream: its session, and its state at its age
        self.vision = None  # the vision encoder's graph

    def switch(self, step):
        for i in list(self.open):
            self.close(i)
        super().switch(step)
        if "graphs" not in self.on:
            self.vision = None
        elif not self.vision:
            with torch.inference_mode():
                self.vision = VisionGraph(self.engine, self.grid)
                self.vision.capture(np.array(self.live[0][0]))

    def masks(self, i, seconds):
        return keep_masks(seconds, KEEP, f"0:{self.videos[i]}")

    # -- opening streams at their age

    def _build(self, i):
        s, past = self.session(), torch.from_numpy(np.load(self.folder / f"{i}-past.npy")).view(torch.bfloat16)
        try:
            with self.without_graphs():
                for seconds in (range(1), range(1, len(past))):  # the first alone, as it is live, because it sets the FP8 scales
                    feed(s, past, seconds, self.masks(i, seconds))
        except torch.OutOfMemoryError:
            release(s)
            raise
        return s

    @torch.inference_mode()
    def start(self, n):
        """Open the first n streams at their ages. Returns the bytes they will grow by in a try, or None if they don't fit."""
        self.reset()
        for i in [i for i in self.open if i >= n]:
            self.close(i)
        try:
            for i in range(n):
                if i not in self.open:
                    s = self.open[i] = self._build(i)
                    length, position, states, *rest = s.state.save()
                    self.starts[i] = (length, position, [[t.cpu() for t in pair] for pair in states], *rest), s.newest
        except torch.OutOfMemoryError:
            self.close(i)
            return None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return sum(buffer_bytes(l, s.state.length + SECONDS * TOKENS) - buffer_bytes(l, s.state.length)
                   for s in self.open.values() for _, l in kv_layers(s))

    @torch.inference_mode()
    def reset(self):
        """Return every open stream to its age, with only the memory it had then."""
        torch.cuda.synchronize()
        for i, (saved, newest) in list(self.starts.items()):
            s = self.open[i]
            try:
                for k, layer in kv_layers(s):
                    if isinstance(layer, VirtualLayer):
                        layer.shrink(saved[0])
                    elif layer.capacity != min(layer.max_length, buffer_length(saved[0])):
                        s.state.cache.layers[k] = resized(layer, saved[0])
            except torch.OutOfMemoryError:  # no room to copy into, so `start` builds it again
                self.close(i)
                continue
            s.state.restore(saved)
            s.newest = newest
            s.pairs.clear()

    def close(self, i):
        if s := self.open.pop(i, None):
            release(s)
        self.starts.pop(i, None)
        torch.cuda.empty_cache()

    # -- serving them

    def _encode(self, pairs):
        """Visual embeddings for [(stream, second)]."""
        if self.vision:
            return [self.vision(np.array(self.live[i][k])) for i, k in pairs]
        if "gpu_preprocess" in self.on or "group" in self.on:
            return list(self.engine.encode_pairs(np.concatenate([self.live[i][k] for i, k in pairs]))[0])
        return [self.open[i]._encode_pair(np.array(self.live[i][k]))[0] for i, k in pairs]

    @torch.inference_mode()
    def add_video(self, pairs, one_pass=False):
        """Add seconds of video, [(stream, second)]: of one stream in one call, or of several streams in one pass."""
        embeddings = self._encode(pairs)
        if one_pass:
            with self.fused.one_pass():
                for pair, embedding in zip(pairs, embeddings, strict=True):
                    self._append([pair], [embedding])
        else:
            self._append(pairs, embeddings)
        torch.cuda.synchronize()

    def _append(self, pairs, embeddings):
        i = pairs[0][0]
        s, seconds = self.open[i], [age(i) + k for _, k in pairs]
        s._append([s.stamp(k) for k in seconds], embeddings, keep_visual=self.masks(i, seconds))
        s.newest = seconds[-1]

    def ask(self, i):
        return self.open[i].ask_memory(LATEST, WORDS)

    def play(self, n, seconds, paced=True):
        """Serve n streams, first come first served. Returns (done, answers, why it stopped early or None).

        done: (stream, arrival, second of video or None for a question, start, end, first token), all times in seconds."""
        done, answers, added, group = [], [], [0] * n, "group" in self.on
        # In `group`, streams take turns, so that they don't all need the GPU in the same second
        due = lambda i, k: not group or (k + 1 + i) % GROUP == 0 or k == seconds - 1
        queue = [e for e in events(n, seconds, True) if e[2] is None or due(*e[1:])]
        stop_ids, self.engine.stop_ids = self.engine.stop_ids, set()  # every answer has WORDS tokens, so that steps are comparable
        begin = time.perf_counter() + .2
        clock = lambda: time.perf_counter() - begin

        def video(streams, at, pairs, one_pass=False):
            start = clock()
            self.add_video(pairs, one_pass)
            for i, arrival in zip(streams, at):
                done.append((i, arrival, max(k for j, k in pairs if j == i), start, clock(), None))
            for i, k in pairs:
                added[i] = k + 1
        try:
            while queue:
                at, i, k = queue.pop(0)
                if paced and clock() < at:
                    time.sleep(at - clock())
                if k is None:
                    arrived = [j for j in range(added[i], seconds) if j + 1 + i / n <= at]
                    if group and arrived:  # a question is asked about all the video so far
                        video([i], [arrived[-1] + 1 + i / n], [(i, j) for j in arrived])
                    start = clock()
                    got = self.ask(i)
                    done.append((i, at, None, start, clock(), start + got.ttft_ms / 1e3))
                    answers.append((i, round(at, 3), got.token_ids))
                else:
                    batch = [(at, i, k)]
                    if "batch" in self.on:  # the video that waits before the next question, from different streams
                        until = clock() if paced else at + .9
                        while queue and len(batch) < TOGETHER and queue[0][2] is not None and queue[0][0] <= until \
                                and queue[0][1] not in [b[1] for b in batch]:
                            batch.append(queue.pop(0))
                    if len(batch) >= FEWEST:
                        arrivals, streams, _ = zip(*batch)
                        video(streams, arrivals, [b[1:] for b in batch], one_pass=True)
                    else:
                        queue[:0] = batch[1:]
                        if added[i] <= k:  # unless a question already added it
                            video([i], [at], [(i, j) for j in range(added[i], k + 1)])
                if paced and clock() - at > 3:
                    return done, answers, "late"
        except torch.OutOfMemoryError:
            return done, answers, "memory"
        finally:
            self.engine.stop_ids = stop_ids
        return done, answers, None

    def try_(self, n, seconds=None, paced=True):
        """One try with n streams. Returns its numbers and the answers. The streams stay as they are at its end."""
        seconds, failed = seconds or SECONDS, dict(streams=n, keeps_up=False, stopped="memory")
        grows, free = self.start(n), torch.cuda.mem_get_info()[0]
        if grows is None or grows + ROOM > free:
            return failed, []
        done, answers, stopped = self.play(n, seconds, paced)
        left, total = torch.cuda.mem_get_info()
        if stopped:
            return dict(failed, stopped=stopped, gpu_bytes=total - left), answers
        of = lambda question: [d for d in done if (d[2] is None) == question]
        share = lambda these: covered((start, end) for *_, start, end, _ in these) / seconds
        late = max(end - at for _, at, _, _, end, _ in of(False) if at > seconds - 15)
        row = dict(streams=n, keeps_up=late < 1, stopped=None, late_ms=late * 1e3, video_ms=share(of(False)) / n * 1e3,
                   video_share=share(of(False)), question_share=share(of(True)), share=share(done),
                   **latencies(of(True)), gpu_bytes=total - left, room=free - grows - ROOM)
        say("TRY", row)
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, answers

    @torch.inference_mode()
    def checksums(self):
        """{stream: a checksum of its recurrent states, keys and values}"""
        return {i: checksum(sum(s.state.tensors(), [])) for i, s in self.open.items()}


def covered(spans):
    """The time that these spans cover. Seconds of video that shared a pass have the same one."""
    total = reached = 0
    for start, end in sorted(spans):
        total, reached = total + max(0, end - max(start, reached)), max(reached, end)
    return total


def latencies(questions):
    times = dict(ttft=[first - at for _, at, _, _, _, first in questions], answer=[end - at for _, at, _, _, end, _ in questions])
    return {f"{name}_p{p}": float(np.percentile(t, p)) * 1e3 for name, t in times.items() for p in (50, 95)} if questions else {}


def checksum(tensors):
    total = 0
    for t in tensors:
        for part in (t.split(4096, 2) if t.dim() == 4 and t.shape[2] > 4096 else [t]):
            x = part.contiguous().view(torch.uint8).flatten().long()
            total = (total * 31 + int((x * (torch.arange(len(x), device=x.device) % 65521 + 1)).sum())) % (2**61 - 1)
    return total


# ---- finding the most streams

def first_guess(streams, row):
    """The most streams that there should be time and memory for, judging by one try."""
    n, room, token = row["streams"], row["room"], 2**14 if "float8" in streams.on else 2**15
    while n < min(MOST, int(row["streams"] / max(row["share"], .01))):
        tokens = (age(n) + SECONDS) * TOKENS
        room -= (tokens if "virtual_memory" in streams.on else min(2**18, buffer_length(tokens))) * token + 2**27
        if room < 0:
            break
        n += 1
    return n


def most(streams, n, limits):
    """Walk from n to the most streams that pass two of at most three tries. Returns it and {n: tries}."""
    tried, n = {}, max(1, min(MOST, n))
    passes = lambda n: sum(t["ok"] for t in tried[n]) == 2
    while 1 <= n <= MOST and n not in tried:
        tried[n] = []
        while max((sum(t["ok"] is ok for t in tried[n]) for ok in (True, False))) < 2:
            row = streams.try_(n)[0]
            over = [k for k in limits if row.get(k, 0) > limits[k]]
            tried[n].append(dict(row, over=over, ok=row["keeps_up"] and not over))
            if row["stopped"] == "memory":  # it won't fit the next time either
                break
        n += 1 if passes(n) else -1
    return max(filter(passes, tried), default=0), tried


def prepare(folder):
    """For each stream, save its past as visual embeddings, and the frames of the minute it plays. Returns the engine, grid and videos."""
    longest = {}
    for q in json.loads(QUESTIONS.read_text()):
        longest[q["video"]] = max(longest.get(q["video"], 0), q["time"])
    unused, videos, order = sorted(longest, key=lambda v: (longest[v], v)), [None] * MOST, sorted(range(MOST), key=age)
    for i in order:  # the shortest video that is long enough, so that long ones are left for the oldest streams
        videos[i] = unused.pop(next(j for j, v in enumerate(unused) if longest[v] >= age(i) + SECONDS))

    def decode(i):
        pairs = [f for _, f in stream_pairs(str(VIDEOS / f"{videos[i]}.mp4"), end=age(i) + SECONDS)]
        if len(pairs) != age(i) + SECONDS:
            raise ValueError(f"{videos[i]} is too short")
        np.save(folder / f"{i}-live.npy", np.stack(pairs[age(i):]))
        return np.concatenate(pairs[:age(i)])
    engine, waiting = load(), {}
    with ThreadPoolExecutor(12) as pool, torch.inference_mode():
        for n, i in enumerate(order):
            for j in order[n:n + 12]:  # all of them decoded at once would take 45 GB
                if j not in waiting:
                    waiting[j] = pool.submit(decode, j)
            past, grid = engine.encode_pairs(waiting[i].result())
            waiting[i] = None
            np.save(folder / f"{i}-past.npy", past.to(torch.bfloat16).view(torch.int16).cpu().numpy())
    return engine, grid, videos


def run(out, steps, smoke=False):
    """A step that fails is recorded as failed, and the next ones still run."""
    steps, limits, earlier = steps or list(NAMES), {}, None
    if steps[0] != "baseline" or set(steps) - set(NAMES):
        raise ValueError(f"steps must begin with baseline, and be among {list(NAMES)}")
    with tempfile.TemporaryDirectory() as folder:
        engine, grid, videos = prepare(Path(folder))
        streams = Streams(engine, grid, videos, Path(folder))
        save(out / "machine.json", dict(gpu=torch.cuda.get_device_name(), cores=os.cpu_count(), videos=videos))
        for step in steps:
            try:
                streams.switch(step)
                if step == "baseline":
                    guess = streams.try_(min(4, MOST), min(SECONDS, 30), paced=False)[0]
                    load_, tried = most(streams, first_guess(streams, guess), {})
                    if not load_:
                        raise RuntimeError(f"the baseline never kept up: {tried}")
                row, answers = streams.try_(load_)
                if row["stopped"] == "late" or step == "batch" and not row["stopped"]:  # few streams share a pass at this load in real time
                    answers = streams.try_(load_, paced=False)[1]
                result = dict(same_load=row, answers=[(i, at, engine.processor.tokenizer.decode(ids, skip_special_tokens=True))
                                                      for i, at, ids in answers])
                sums = streams.checksums()
                if earlier:
                    result["same_as"] = dict(step=earlier[0], states=sum(sums[i] == v for i, v in earlier[1].items()), of=len(earlier[1]))
                if step in ROUNDS_DIFFERENTLY:
                    earlier = step, sums
                if step == "baseline":  # its slowest try sets the limits, so that chance alone doesn't fail a step
                    passed = [t for t in (row, *tried[load_]) if t["keeps_up"]]
                    limits, best = {k: max(t[k] for t in passed) + NOISE for k in LIMITED if k in passed[0]}, load_
                else:
                    best, tried = most(streams, first_guess(streams, row) if "share" in row else load_, {} if step == "group" else limits)
                save(out / f"{step}.json", dict(result, most=best, limits=limits, tried=tried))
            except Exception:
                if smoke or step == "baseline":
                    raise
                traceback.print_exc()
                save(out / f"{step}.json", dict(failed=traceback.format_exc()))


# ---- the post's numbers

def report(data):
    machines = defaultdict(dict)
    for name, row in data.items():
        folder, _, step = name.rpartition("/")
        machines[folder][step] = row
    for number, steps in enumerate(machines.values(), 1):
        about = steps["machine"]
        print(f"\n== Machine {number}: {about['gpu']}, {about['cores']} CPU cores")
        print("limits:", ", ".join(f"{k} {v:.1f} ms" for k, v in steps["baseline"]["limits"].items()))
        print("\nstep | streams | $ per stream-hour | ms per second of video | TTFT p50 / p95 | answer p50 / p95 | the next one failed by | state")
        for step, name in NAMES.items():
            if not (x := steps.get(step)) or "failed" in x:
                continue
            passed = [t for t in x["tried"][str(x["most"])] if t["ok"]]
            mid = lambda k: median(t[k] for t in passed)
            video_ms = median(t["video_ms"] for t in (x["same_load"], *x["tried"][str(x["most"])]) if t["streams"] == x["most"] and t["keeps_up"])
            failed = {t["stopped"] if t["stopped"] == "memory" else "video" if not t["keeps_up"] else "latency"
                      for t in x["tried"].get(str(x["most"] + 1), []) if not t["ok"]}
            same = x.get("same_as")
            same = "" if not same else f"same bits as {same['step']}" if same["states"] == same["of"] else "rounds differently"
            print(f"{name} | {x['most']} | ${PRICE / x['most']:.2f} | {video_ms:.0f} | {mid('ttft_p50'):.0f} / {mid('ttft_p95'):.0f} | "
                  f"{mid('answer_p50'):.0f} / {mid('answer_p95'):.0f} | {' or '.join(sorted(failed))} | {same}")
            if step in ("baseline", "batch"):
                print(f"    out of every second: {mid('video_share') * 1e3:.0f} ms of video and {mid('question_share') * 1e3:.0f} ms of "
                      f"questions, {mid('gpu_bytes') / 1e9:.0f} GB in use")


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "report":
        report(recorded(RESULTS / "streams.json"))
    elif job == "pack":
        save(RESULTS / "streams.json", {f"{n}/{k}": v for n, f in enumerate(rest, 1) for k, v in recorded(Path(f)).items()})
    else:
        small = "smoke" in rest
        if small:
            MOST, SECONDS, OLDEST = 4, 12, 60
        run(OUT / rest[0], [r for r in rest[1:] if r != "smoke"], small)
        say("DONE", job)
