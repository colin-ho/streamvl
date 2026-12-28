"""Three checks on the write-up's open limitations. See modal_runs/modal_limits.py.

  fetch     download the held-out questions' videos (CPU only)
  baseline  no caching: encode and prefill the whole history again for every request
  heldout   random token dropping on videos no earlier run has touched
  streams   how many real-time streams one GPU keeps up with, both caches on
"""
import json
import sys
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.live_omission import VISUAL, kept
from scripts.questions import LAST, ovo, path, questions
from scripts.streamingbench import load, pairs

REF = Path("/cache/results/c008e968008029e27af401e3c5d3703772aa5db7")
OUT = Path("/out")
HELD = OUT / "heldout.json"
TARGET = 3520  # visual tokens per append, as in the development runs
POLICIES = {"all": (220, 0), "drop25-s0": (165, 0), "drop25-s1": (165, 1),
            "drop25-s2": (165, 2), "drop44-s0": (124, 0)}
SECONDS, ASK_EVERY, ANSWER = 60, 15, 16
LEVELS = (1, 2, 4, 8, 10, 12, 14)
ASK = "What is happening in the latest frames? Answer in one short sentence."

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


# ---- held-out download

class Joined:
    """The OVO-Bench archive as one seekable file, read by byte range."""

    def __init__(self, parts):
        import io
        from scripts.fetch_videos import OVO, read_range
        ends = [sum(parts[:i + 1]) for i in range(len(parts))]

        class Raw(io.RawIOBase):
            at = 0
            readable = seekable = lambda s: True
            tell = lambda s: s.at

            def seek(s, offset, whence=0):
                s.at = offset + (0, s.at, ends[-1])[whence]
                return s.at

            def readinto(s, buffer):
                if s.at >= ends[-1]:
                    return 0
                part = next(i for i, e in enumerate(ends) if s.at < e)
                length = min(len(buffer), ends[part] - s.at)
                start = s.at - (ends[part] - parts[part])
                buffer[:length] = read_range(OVO + "abcde"[part], start, length)
                s.at += length
                return length
        self.file = io.BufferedReader(Raw(), 1 << 12)


def fetch():
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    from scripts.fetch_videos import fetch_ovo, fetch_sb
    index = json.loads((ROOT / "evals/ovo_videos.json").read_text())
    found = {}
    with tarfile.open(fileobj=Joined(index["parts"]).file, mode="r:") as tar:
        for m in tar:
            if m.isfile():
                found[m.name] = [m.offset_data, m.size]
    say("TAR", len(found), "files, e.g.", next(iter(found)))
    known = next(iter(index["files"]))
    prefix = next(n for n in found if n.endswith("/" + known))[:-len(known)]
    files = {n[len(prefix):]: v for n, v in found.items() if n.startswith(prefix)}
    if any(files.get(n) != v for n, v in index["files"].items()):
        raise ValueError("offsets disagree with evals/ovo_videos.json")
    items = [dict(q, path=str(OUT / "data/ovo" / q["video"]))
             for q in ovo({n: s for n, (_, s) in files.items()}, heldout=True)]
    # Same rules as development: the 201 archive keeps its 240 s limit.
    for first, last in ((101, LAST), (201, 240)):
        for vid, qs in load(ROOT / "data/sb/questions.csv", "heldout", first, last).items():
            items += [dict(id=q["id"], source=f"sb{first}", video=str(vid), time=q["time"],
                           kind="recall" if q["clue"] == "Prior" else "current", task=q["task"],
                           question=q["question"], answer=q["answer"], wrong=q["wrong"],
                           path=str(OUT / f"data/sb/sample_{vid}/video.mp4")) for q in qs]
    dev = {(s, q["video"]) for s in ("sb101", "sb201", "ovo") for q in questions(s)}
    if dev & {(q["source"], q["video"]) for q in items}:
        raise ValueError("a held-out video is in the development set")
    index["files"] = files
    jobs = sorted({(q["source"] == "ovo", q["video"]) for q in items})
    say("HELD OUT", len(items), "questions", len(jobs), "videos")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: fetch_ovo(j[1], OUT / "data/ovo", index) if j[0]
                      else fetch_sb(int(j[1]), OUT / "data/sb"), jobs))
    if not all(Path(q["path"]).stat().st_size for q in items):
        raise ValueError("empty video")
    save(HELD, items)
    say("FETCHED", sum(Path(p).stat().st_size for p in {q["path"] for q in items}) / 1e9, "GB")


# ---- shared GPU helpers

def frames_ahead(videos, groups, file_of):
    """Decode the next video while the current one is on the GPU."""
    from concurrent.futures import ThreadPoolExecutor
    from scripts.streamingbench import decode_grid
    with ThreadPoolExecutor(1) as pool:
        def submit(v):
            qs = groups[v]
            return pool.submit(decode_grid, file_of(qs[0]), 2 * pairs(qs[-1]["time"], 2), 2)
        waiting = submit(videos[0]) if videos else None
        for i, v in enumerate(videos):
            frames = waiting.result()
            waiting = submit(videos[i + 1]) if i + 1 < len(videos) else None
            yield v, frames


def flash_only(torch):
    """cuDNN rebuilds its attention kernel for every new length, so never let SDPA pick it."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def unfinished(videos, folder, tag):
    """(file, video) for each video without a saved result, so a stopped run can resume."""
    files = [(folder / f"{tag}-{i:03}.json", v) for i, v in enumerate(videos)]
    return [(f, v) for f, v in files if not f.exists()]


def lap(torch, clock):
    torch.cuda.synchronize()
    clock.append(time.perf_counter())
    return round((clock[-1] - clock[-2]) * 1e3, 2)


# ---- 1. baseline accuracy

def baseline(index, workers, out, smoke):
    import torch
    from accuracy import Scorer, rotations
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession

    class Fresh(Engine):
        def _pick(self, hidden):  # keep the logits the ordinary path would argmax
            self.logits = self.model.lm_head(hidden[:, -1])
            return self.logits.argmax(-1)

    items = questions("sb101") + questions("ovo")
    old = {r["id"]: r for s in ("sb101", "ovo")
           for r in map(json.loads, (REF / f"baseline-{s}.jsonl").open())}
    if len(items) != 1151 or {q["id"] for q in items} != set(old):
        raise ValueError("questions differ from the cached reference")
    groups = by_video(items)
    if smoke:  # one short video, and the single longest request
        longest = max(items, key=lambda q: q["time"])
        groups = {"101": groups["101"], longest["video"]: [longest]}
        videos = list(groups)
    else:
        videos = split(groups, lambda qs: sum(q["time"] * (12 + .006 * q["time"]) for q in qs),
                       workers)[index]
    todo = unfinished(videos, out / "baseline", f"{'smoke-' if smoke else ''}{index}")
    engine = Fresh()
    scorer, layout = Scorer(engine), MemorySession(engine, fps=2, max_pairs=1)
    say("MODEL", torch.cuda.get_device_name(), torch.__version__, len(videos), "videos")

    def request(q, frames):
        n = pairs(q["time"], 2)
        text = prompt(q, layout.stamp(n - 1))
        turns = list(rotations(q))
        clock = [time.perf_counter()]
        inputs = engine.preprocess(frames[:2 * n], range(2 * n), 2, text + turns[0][0])
        ms = {"preprocess": lap(torch, clock)}
        inputs = inputs.to("cuda")
        ms["transfer"] = lap(torch, clock)
        vision = engine.encode_vision(inputs)
        ms["vision"] = lap(torch, clock)
        layout.grid = tuple(inputs["video_grid_thw"][0, 1:].tolist())
        first = inputs["input_ids"]
        del inputs
        # The whole history again, in one pass. Nothing survives from any earlier question.
        fresh = MemorySession(engine, fps=2, max_pairs=1)
        fresh.grid, fresh.memory_start, fresh.newest = layout.grid, 0, n - 1
        fresh._append([layout.stamp(p) for p in range(n)], list(vision.split(VISUAL)))
        ms["history"] = lap(torch, clock)
        length = fresh.state.length
        got = scorer.ask(fresh, q, text)  # orderings differ only after the history
        ms["orderings"] = lap(torch, clock)
        del fresh
        chosen, logits = got["chosen"], got["letter_logits"]
        separate = None
        if smoke or sha256(q["id"].encode()).digest()[0] % 4 == 0:
            # The ordinary uncached request, history and question in a single prefill.
            layout.pairs = {p: range(VISUAL) for p in range(n)}  # lengths only
            built = layout.build_inputs(text + turns[0][0], range(n))
            if not torch.equal(built["input_ids"].cpu(), first.cpu()):
                raise ValueError("prompt differs from the processor's")
            cache, _ = engine.prefill(built, vision)
            del cache
            separate = engine.logits[0, scorer.letters[:len(logits[0])]].float().tolist()
            ms["separate"] = lap(torch, clock)
        ref = old[q["id"]]
        right = [c == q["answer"] for c in chosen]
        asked = len(layout.question_ids(text + turns[0][0])[0])
        if (ref["pair_count"] != n or ref["history_tokens"] != length or
                length + asked != first.shape[1]):
            raise ValueError("different prompt length from the cached run")
        return dict(id=q["id"], source=q["source"], video=q["video"], time=q["time"],
                    kind=q["kind"], pair_count=n, tokens=first.shape[1], chosen=chosen,
                    right=right, score=sum(right) / len(right), letter_logits=logits, ms=ms,
                    separate=separate,
                    cached=dict(score=ref["score"], right=ref["right"], chosen=ref["chosen"],
                                letter_logits=ref["letter_logits"]))

    with torch.inference_mode():
        for i, ((file, _), (v, frames)) in enumerate(
                zip(todo, frames_ahead([v for _, v in todo], groups, path))):
            rows = [request(q, frames) for q in groups[v]]
            torch.cuda.empty_cache()
            save(file, rows)
            say(f"VIDEO {i + 1}/{len(todo)} questions {len(rows)} to {rows[-1]['time']:g}s",
                f"score {sum(r['score'] for r in rows) / len(rows):.3f}",
                f"cached {sum(r['cached']['score'] for r in rows) / len(rows):.3f}",
                f"last ms {rows[-1]['ms']}" if smoke or i % 20 == 0 else "",
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    say("DONE baseline", index)


# ---- 2. held-out videos

def heldout(index, workers, out, smoke):
    from contextlib import nullcontext
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from accuracy import Scorer
    from scripts.budget import batches
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    items = json.loads(HELD.read_text())
    groups = by_video([dict(q, video=q["source"] + "/" + q["video"]) for q in items])
    videos = split(groups, lambda qs: qs[-1]["time"], workers)[index]
    if smoke:
        videos = videos[:2]  # the shortest and the longest
    flash_only(torch)
    todo = unfinished(videos, out / "heldout", f"{'smoke-' if smoke else ''}{index}")
    engine = Engine()
    scorer = Scorer(engine)
    names = list(POLICIES)
    say("MODEL", torch.cuda.get_device_name(), torch.__version__, len(videos), "videos")

    def trial(qs, features, grid, keep, seed):
        s = MemorySession(engine, fps=2, max_pairs=1)
        s.grid, s.memory_start = grid, 0
        key, rows = f"{seed}:{qs[0]['video']}", []
        for q in qs:
            begin, stop = s.newest + 1, pairs(q["time"], 2)
            masks = []
            for i in range(begin, stop):
                m = torch.zeros(VISUAL, dtype=torch.bool)
                m[kept(i, keep, key)] = True
                masks.append(m)
            counts = [int(m.sum()) for m in masks]
            for ix in batches(begin, counts, target=TARGET):
                mask = None if keep == VISUAL else torch.stack(masks[ix.start - begin:ix.stop - begin])
                with nullcontext() if s.state.length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    s._append([s.stamp(i) for i in ix], features[ix.start:ix.stop], keep_visual=mask)
                s.newest = ix.stop - 1
            if s.newest + 1 != stop:
                raise ValueError("history does not reach the question")
            got = scorer.ask(s, q, prompt(q, s.latest_stamp))
            rows.append(dict(id=q["id"], tokens=s.state.length, pair_count=stop, score=got["score"],
                             right=[c == q["answer"] for c in got["chosen"]],
                             letter_logits=got["letter_logits"]))
        return rows

    with torch.inference_mode():
        for i, ((file, _), (v, frames)) in enumerate(
                zip(todo, frames_ahead([v for _, v in todo], groups, lambda q: q["path"]))):
            qs = groups[v]
            enc = MemorySession(engine, fps=2, max_pairs=1)
            features = [enc._encode_pair(frames[2 * k:2 * k + 2])[0] for k in range(len(frames) // 2)]
            if any(len(x) != VISUAL for x in features):
                raise ValueError("unexpected visual grid")
            order = names[i % len(names):] + names[:i % len(names)]
            runs = {n: trial(qs, features, enc.grid, *POLICIES[n]) for n in order}
            for n, (keep, _) in POLICIES.items():
                for a, b in zip(runs[n], runs["all"], strict=True):
                    if b["tokens"] - a["tokens"] != (VISUAL - keep) * (a["pair_count"] - 1):
                        raise ValueError("wrong number of tokens dropped")
            save(file, dict(video=v, questions=[{k: q[k] for k in ("id", "source", "video", "time", "kind", "task")}
                                          for q in qs], runs={n: runs[n] for n in names}))
            del features
            torch.cuda.empty_cache()
            say(f"VIDEO {i + 1}/{len(todo)} questions {len(qs)} to {qs[-1]['time']:g}s",
                {n: round(sum(r["score"] for r in runs[n]) / len(qs), 3) for n in names})
    say("DONE heldout", index)


# ---- 3. concurrent streams

def events(n, seconds, asking):
    """Arrivals in order: (time, stream, pair) or (time, stream, None) for a question.

    Pair k covers second k, so it arrives at k + 1. Streams are spread over the second,
    and questions over the ASK_EVERY window, so nothing lines up by construction.
    """
    out = [(k + 1 + i / n, i, k) for i in range(n) for k in range(seconds)]
    if asking:
        out += [(t + .5 / n + ASK_EVERY * i / n, i, None) for i in range(n)
                for t in range(5, seconds, ASK_EVERY) if t + ASK_EVERY * i / n < seconds]
    return sorted(out, key=lambda e: e[0])


def measure(n, seconds, done):
    """Delays from arrival, and whether pairs still finish within a second near the end."""
    pct = lambda x, p: round(sorted(x)[round(p * (len(x) - 1))] * 1e3, 1) if x else None
    delay = [(a, e - a) for a, _, k, _, e, _, _ in done if k is not None]
    late = [d for a, d in delay if a > seconds - 15]
    ttft = [f - a for a, _, k, _, _, f, _ in done if k is None]
    work = [e - s for _, _, k, s, e, _, _ in done if k is not None]
    return dict(streams=n, pair_ms=pct(work, .5), delay_p50=pct([d for _, d in delay], .5),
                delay_p95=pct([d for _, d in delay], .95), delay_max=pct([d for _, d in delay], 1),
                late_max=pct(late, 1), ttft_p50=pct(ttft, .5), ttft_p95=pct(ttft, .95),
                ttft_max=pct(ttft, 1), questions=len(ttft),
                answer_tokens=[t for *_, t in done if t], keeps_up=max(late) < 1)


def streams(out, smoke):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from scripts.streamingbench import decode_grid
    from streamvl.engine import Engine
    from streamvl.memory import MemorySession
    seconds, levels = (20, (1, 4)) if smoke else (SECONDS, LEVELS)
    groups = by_video(questions("sb101"))
    chosen = [v for v in sorted(groups, key=int) if groups[v][-1]["time"] >= SECONDS][:max(levels)]
    if len(chosen) != max(levels):
        raise ValueError("not enough videos")
    with ThreadPoolExecutor(4) as pool:
        clips = list(pool.map(lambda v: decode_grid(path(groups[v][0]), 2 * seconds, 2), chosen))
    flash_only(torch)
    engine = Engine()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__, "clips", len(clips),
        next(l for l in open("/proc/cpuinfo") if "model name" in l).split(":")[1].strip())

    def run(n, asking, paced=True, until=seconds):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sessions, done = [MemorySession(engine, fps=2, max_pairs=1) for _ in range(n)], []
        start = time.perf_counter()
        now = lambda: time.perf_counter() - start
        for at, i, k in events(n, until, asking):  # first come, first served
            if paced and now() < at:
                time.sleep(at - now())
            begin, first, tokens = now(), None, 0
            if k is not None:
                sessions[i].add_pair(k, clips[i][2 * k:2 * k + 2])
            else:
                got = sessions[i].ask_memory(ASK, ANSWER)
                first, tokens = begin + got.ttft_ms / 1e3, len(got.token_ids)
            done.append((at, i, k, begin, now(), first, tokens))
        return dict(asking=asking, **measure(n, until, done),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    kv_gb=round(sum(t.nbytes for s in sessions for t in s.state.tensors()[1]) / 1e9, 2),
                    busy=round(sum(e - s for _, _, _, s, e, _, _ in done) / until, 3), events=done)

    with torch.inference_mode():
        run(2, True, paced=False, until=12)
        say("WARM")
        rows = []
        for n in levels:
            for asking in (False, True):
                r = run(n, asking)
                rows.append(r)
                save(out / f"streams/{'smoke-' if smoke else ''}{n:02}-{'ask' if asking else 'watch'}.json", r)
                say("LEVEL", json.dumps({k: v for k, v in r.items() if k not in ("events", "answer_tokens")}))
    say("DONE streams")


if __name__ == "__main__":
    job, name, *rest = sys.argv[1:]
    if job == "fetch":
        fetch()
    elif job == "streams":
        streams(OUT / name, rest == ["smoke"])
    else:
        {"baseline": baseline, "heldout": heldout}[job](
            int(rest[0]), int(rest[1]), OUT / name, rest[2:] == ["smoke"])
