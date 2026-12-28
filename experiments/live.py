"""What a stream costs while it runs: pairs arrive one per second and questions interrupt them.

  python experiments/live.py {replay,streams,dropping,profile,sampling} <out> [smoke]
  python experiments/live.py pack <out>...   writes results/live.json
  python experiments/live.py report          prints the post's numbers from it

  replay    one stream in real time, finishing each answer first or interleaving it with new pairs
  streams   up to 14 streams at once in real time, with and without questions
  dropping  18 minutes of one stream with 220, 165 or 124 tokens kept per pair, language model only
  profile   how much of a pair's time the GPU spends computing
  sampling  2 fps against 1 fps plus the newest pair, encoding included
"""
import json
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (FULL, LONGER, OUT, QUESTION, RESULTS, VISUAL, by_video, feed, frames_ahead,
                                keep_masks, load, now, pack, recorded, save, say)
from streamvl.session import Answer, MemorySession
from streamvl.video import PAIR, latest_samples, stream_pairs

DETAILED = "Describe step by step, in detail, everything the person has done so far."
SHORT = "What is the person doing right now? Answer in one short sentence."
LATEST = "What is happening in the latest frames? Answer in one short sentence."
LEVELS = (1, 2, 4, 8, 10, 12, 14)  # streams at once
ASK_EVERY = 15  # seconds between one stream's questions
KEEP = (220, 165, 124)
MARKS = (60, 300, 600, 900, 1080)


# ---- one stream in real time

class Feeder(threading.Thread):
    """Release each pair when its second frame would have been captured, dropping the oldest if the queue is full."""

    def __init__(self, source, fps, limit):
        super().__init__(daemon=True)
        self.source, self.fps, self.limit, self.dropped = source, fps, limit, []
        self.queue, self.wake, self.ready = deque(), threading.Condition(), threading.Event()
        self.origin, self.finished, self.error = None, False, None

    def run(self):
        try:
            first = None
            for index, frames in self.source:
                if first is None:
                    first = index
                    self.origin = time.perf_counter()  # decoding has started; start the clock
                    self.ready.set()
                available = ((index - first) * PAIR + PAIR - 1) / self.fps
                time.sleep(max(0, self.origin + available - time.perf_counter()))
                with self.wake:
                    if len(self.queue) == self.limit:
                        self.dropped.append(self.queue.popleft()[1])
                    self.queue.append((available, index, frames))
                    self.wake.notify()
        except Exception as error:
            self.error = error
        finally:
            with self.wake:
                self.finished = True
                self.ready.set()
                self.wake.notify()


def play(session, source, questions, policy, queue_limit=16, answer=Answer):
    """Play `source` in real time. questions: (arrival, text, max_new_tokens). One worker takes pairs and
    questions in arrival order. A pair that arrives during an answer waits for the end of it under "finish",
    and for the next token under "interleave". Times are seconds since the start."""
    if policy not in ("finish", "interleave"):
        raise ValueError(policy)
    pairs, asked, waiting = [], [], deque(sorted(questions))
    feeder = Feeder(source, session.fps, queue_limit)
    feeder.start()
    feeder.ready.wait()
    clock = lambda: time.perf_counter() - feeder.origin

    def take_pair(before=float("inf")):
        with feeder.wake:
            if feeder.queue and feeder.queue[0][0] <= before:
                return feeder.queue.popleft()

    def ingest(item):
        available, index, frames = item
        started = clock()
        session.add_pair(index, frames)
        pairs.append((available, started, clock()))

    def respond(arrival, text, max_new_tokens):
        current = answer(session, text, max_new_tokens)
        record = dict(arrival=arrival, newest_pair=session.newest, tokens=[])
        asked.append(record)
        while not current.done:
            item = take_pair() if policy == "interleave" and record["tokens"] else None
            if item:
                current.pause()
                while item:
                    ingest(item)
                    item = take_pair()
                current.resume()
            current.step()
            record["tokens"].append(clock())
        record["text"] = current.text

    while True:
        if feeder.error:
            raise feeder.error
        due = waiting[0][0] if waiting else float("inf")
        item = take_pair(before=due)
        if item:
            ingest(item)
        elif due <= clock():
            respond(*waiting.popleft())
        else:
            with feeder.wake:
                if not feeder.queue:
                    if feeder.finished:
                        break  # the stream ended; questions due later are never asked
                    feeder.wake.wait(timeout=min(1.0, max(0, due - clock())))
    return dict(policy=policy, pairs=pairs, questions=asked, dropped=len(feeder.dropped))


def delays(run, fps=2):
    """Milliseconds, except max_age_s: the oldest that the newest ingested frame gets, checked every 10 ms."""
    age, newest, finished = 0, -1 / fps, deque(sorted(run["pairs"], key=lambda p: p[2]))
    for tick in range(int(finished[-1][0] * 100)):
        while finished and finished[0][2] <= tick / 100:
            newest = finished.popleft()[0]
        age = max(age, tick / 100 - newest)
    return dict(ttft=median(1e3 * (q["tokens"][0] - q["arrival"]) for q in run["questions"]),
                max_pair_delay=max(1e3 * (done - available) for available, _, done in run["pairs"]),
                max_token_gap=max(1e3 * (b - a) for q in run["questions"] for a, b in zip(q["tokens"], q["tokens"][1:])),
                max_age_s=age)


def replay(out, smoke):
    history, seconds, every = (10, 20, 4.3) if smoke else (600, 45, 4.3)
    session = MemorySession(load())
    for index, frames in stream_pairs(LONGER, end=history):
        session.add_pair(index, frames)
    start = session.state.save()
    arrivals = [2.3 + i * every for i in range(int((seconds - 2.3) / every))]
    for cap in (64, 240):  # short and long questions alternate
        questions = [(t, *((DETAILED, cap) if i % 2 else (SHORT, 24))) for i, t in enumerate(arrivals)]
        for policy in ("finish", "interleave"):
            run = play(session, stream_pairs(LONGER, start=history, end=history + seconds), questions, policy)
            save(out / "replay" / f"{cap}-{policy}.json", run)
            say(cap, policy, {k: round(v, 2) for k, v in delays(run).items()})
            session.state.restore(start)  # rewind for the next one
            for pair in [p for p in session.pairs if p >= history]:
                del session.pairs[pair]
            session.newest = history - 1


# ---- several streams in real time

def events(n, seconds, asking):
    """Arrivals in order: (time, stream, pair), or (time, stream, None) for a question. Pair k covers second k,
    so it arrives at k + 1. Streams are spread over the second and questions over ASK_EVERY, so none coincide."""
    out = [(k + 1 + i / n, i, k) for i in range(n) for k in range(seconds)]
    if asking:
        out += [(t + .5 / n + ASK_EVERY * i / n, i, None) for i in range(n)
                for t in range(5, seconds, ASK_EVERY) if t + ASK_EVERY * i / n < seconds]
    return sorted(out, key=lambda e: e[0])


def measure(seconds, done):
    """done: (arrival, pair or None, start, end, first token). Times in ms."""
    work = [e - s for _, k, s, e, _ in done if k is not None]
    late = [e - at for at, k, _, e, _ in done if k is not None and at > seconds - 15]
    ttft = [first - at for at, k, _, _, first in done if k is None]
    return dict(pair_ms=round(median(work) * 1e3, 1), late_max_ms=round(max(late) * 1e3, 1), questions=len(ttft),
                ttft_ms=round(median(ttft) * 1e3, 1) if ttft else None, keeps_up=max(late) < 1)


def streams(out, smoke):
    from experiments.data import path, questions
    seconds, levels = (20, (1, 4)) if smoke else (60, LEVELS)
    groups = by_video(questions("sb101"))
    chosen = [path(groups[v][0]) for v in sorted(groups, key=int) if groups[v][-1]["time"] >= 60][:max(levels)]
    if len(chosen) != max(levels):
        raise ValueError("not enough videos")
    with ThreadPoolExecutor(4) as pool:
        clips = list(pool.map(lambda file: [f for _, f in stream_pairs(file, end=seconds)], chosen))
    engine = load()

    def run(n, asking, paced=True, until=seconds):
        torch.cuda.empty_cache()
        sessions, done = [MemorySession(engine, fps=2, max_pairs=1) for _ in range(n)], []
        start = time.perf_counter()
        clock = lambda: time.perf_counter() - start
        for at, i, k in events(n, until, asking):  # first come, first served
            if paced and clock() < at:
                time.sleep(at - clock())
            begin, first = clock(), None
            if k is None:
                first = begin + sessions[i].ask_memory(LATEST, 16).ttft_ms / 1e3
            else:
                sessions[i].add_pair(k, clips[i][k])
            done.append((at, k, begin, clock(), first))
        return dict(streams=n, asking=asking, **measure(until, done))

    run(2, True, paced=False, until=12)
    for n in levels:
        for asking in (False, True):
            row = run(n, asking)
            save(out / "streams" / out.name / f"{n:02}-{'ask' if asking else 'watch'}.json", row)
            say(row)


# ---- the cost of one pair

def encoded(engine, seconds):
    """A session's grid, and the visual embeddings of each second of LONGER."""
    frames, _ = next(frames_ahead([(LONGER, 2 * seconds, (FULL,))]))
    encoder = MemorySession(engine, fps=2, max_pairs=1)
    features = [encoder._encode_pair(frames[FULL][2 * k:2 * k + 2])[0] for k in range(seconds)]
    if any(len(x) != VISUAL for x in features):
        raise ValueError("unexpected visual grid")
    return encoder.grid, features


def one_pair(session, features, i, keep):
    """Append pair i on its own. Milliseconds."""
    start = now()
    session._append([session.stamp(i)], [features[i]], keep_visual=keep_masks([i], keep))
    session.newest = i
    return (now() - start) * 1e3


def dropping(out, smoke):
    seconds, repeats, marks = (90, 1, (60, 90)) if smoke else (1080, 2, MARKS)
    engine = load()
    grid, features = encoded(engine, seconds)

    def run(keep, features):
        torch.cuda.empty_cache()
        session, pair_ms, seen = MemorySession(engine, fps=2, max_pairs=1), [], {}
        session.grid = grid
        for i in range(len(features)):
            pair_ms.append(round(one_pair(session, features, i, keep), 2))
            if i + 1 in marks:
                seen[str(i + 1)] = dict(ttft=median(session.ask_memory(QUESTION, 2).ttft_ms for _ in range(5)),
                                        kv=sum(t.nbytes for t in session.state.tensors()[1]), tokens=session.state.length)
        return dict(keep=keep, pair_ms=pair_ms, marks=seen)

    for keep in KEEP:
        run(keep, features[:30])  # warm up
    for rep in range(repeats):
        for keep in KEEP if rep % 2 == 0 else KEEP[::-1]:
            row = run(keep, features)
            save(out / "dropping" / f"{keep}-{rep}.json", row)
            say("kept", keep, "ms per pair in the last minute", round(mean(row["pair_ms"][-60:]), 1))


def union(spans):
    """Total length covered by possibly overlapping (start, end) spans."""
    total, reach = 0, float("-inf")
    for a, b in sorted(spans):
        total += max(0, b - max(a, reach))
        reach = max(reach, b)
    return total


def profile(out, smoke, count=20):
    marks, repeats = ((60,), 1) if smoke else ((60, 600), 2)
    engine = load()
    grid, features = encoded(engine, marks[-1] + 2 * count + 5)

    def run(keep, mark):
        session = MemorySession(engine, fps=2, max_pairs=1)
        session.grid = grid
        feed(session, features, range(mark), keep_masks(range(mark), keep))
        for i in range(mark, mark + 5):
            one_pair(session, features, i, keep)
        plain = [one_pair(session, features, i, keep) for i in range(mark + 5, mark + 5 + count)]
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as trace:
            for i in range(mark + 5 + count, mark + 5 + 2 * count):
                one_pair(session, features, i, keep)
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            trace.export_chrome_trace(f.name)
            events = json.loads(Path(f.name).read_text())["traceEvents"]
        gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        return dict(keep=keep, history=mark, wall_ms=median(plain), operations=len(gpu) / count,
                    gpu_ms=union([(e["ts"], e["ts"] + e["dur"]) for e in gpu]) / 1e3 / count)

    run(124, 30)  # warm up
    rows = []
    for rep in range(repeats):
        for mark in marks:
            for keep in (220, 124) if rep % 2 == 0 else (124, 220):
                rows.append(run(keep, mark))
                say(rows[-1])
    save(out / "profile.json", rows)


def sampling(out, smoke):
    marks, repeats = ((60,), 1) if smoke else ((60, 600, 1080), 3)
    engine = load()
    frames = next(frames_ahead([(LONGER, 2 * marks[-1], (FULL,))]))[0][FULL]

    def run(fps, seconds):
        session, spent, rows = MemorySession(engine, fps=fps, max_pairs=1), [], []
        step = 2 // fps  # seconds of video in a pair
        for k in range(seconds // step):
            pair = frames[2 * step * k:2 * step * (k + 1):step]
            start = now()
            session._append([session.stamp(k)], [session._encode_pair(pair)[0]])
            session.newest = k
            spent.append((now() - start) * 1e3)
            at = (k + 1) * step
            if at in marks:
                waits = []
                for _ in range(5):
                    if fps == 2:
                        waits.append(session.ask_memory(QUESTION, 2).ttft_ms)
                        continue
                    latest, start = latest_samples(at, 2), time.perf_counter()
                    with session.refreshed(tuple(i / 2 for i in latest), frames[list(latest)], at):
                        waits.append((time.perf_counter() - start) * 1e3 + session.ask_memory(QUESTION, 2).ttft_ms)
                rows.append(dict(fps=fps, mark=at, ms_per_second=sum(spent[-(60 // step):]) / 60, ttft=median(waits)))
        return rows

    for fps in (2, 1):
        run(fps, 60)  # warm up
    rows = []
    for rep in range(repeats):
        for fps in (2, 1) if rep % 2 == 0 else (1, 2):
            rows += run(fps, marks[-1])
    save(out / "sampling.json", rows)


# ---- report

def report(data):
    print("Finishing an answer first, or interleaving it with new pairs")
    for name in ("64-finish", "64-interleave", "240-finish", "240-interleave"):
        print(f"  {name}:", {k: round(v, 2) for k, v in delays(data[f"replay/{name}"]).items()})

    print("\nMost streams that kept up")
    machines = defaultdict(list)
    for name, row in data.items():
        if name.startswith("streams/"):
            machines[name.split("/")[1]].append(row)
    for name, rows in sorted(machines.items()):
        most = [max(r["streams"] for r in rows if r["keeps_up"] and r["asking"] == a) for a in (False, True)]
        ms = [r["pair_ms"] for r in rows]
        print(f"  {name}: {min(ms):.0f} to {max(ms):.0f} ms per pair, {most[0]} without questions, {most[1]} with")

    print("\nTokens kept per pair: ms per pair in the first and last minute, KV cache, tokens")
    for keep in KEEP:
        runs = [r for name, r in data.items() if name.startswith(f"dropping/{keep}-")]
        end = runs[0]["marks"]["1080"]
        print(f"  {keep}: {mean(mean(r['pair_ms'][:60]) for r in runs):.1f}, {mean(mean(r['pair_ms'][-60:]) for r in runs):.1f}, "
              f"{end['kv'] / 2**30:.2f} GiB, {end['tokens']}")

    print("\nOne pair with ten minutes cached: GPU computing, idle and total ms, GPU operations")
    for keep in (220, 124):
        rows = [r for r in data["profile"] if (r["keep"], r["history"]) == (keep, 600)]
        gpu, wall = (mean(r[k] for r in rows) for k in ("gpu_ms", "wall_ms"))
        print(f"  {keep}: {gpu:.1f}, {wall - gpu:.1f}, {wall:.1f}, {rows[0]['operations']:.0f}")

    print("\nFrame rate: ms per second of video, TTFT")
    for fps, mark in sorted({(r["fps"], r["mark"]) for r in data["sampling"]}, reverse=True):
        rows = [r for r in data["sampling"] if (r["fps"], r["mark"]) == (fps, mark)]
        print(f"  {fps} fps{' plus newest pair' if fps == 1 else ''}, {mark} s in:",
              *(f"{median(r[k] for r in rows):.0f}" for k in ("ms_per_second", "ttft")))


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "report":
        report(recorded(RESULTS / "live.json"))
    elif job == "pack":
        pack("live.json", rest)
    else:
        with torch.inference_mode():
            {"replay": replay, "streams": streams, "dropping": dropping, "profile": profile,
             "sampling": sampling}[job](OUT / rest[0], rest[1:] == ["smoke"])
        say("DONE", job)
