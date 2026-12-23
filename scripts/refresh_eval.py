"""Does one fresh frame pair at question time make up for slow background sampling?

Three fixed strategies answer every question, plus a no-video baseline:
  2 fps            background sampling at 2 fps
  0.5 fps          background sampling at 0.5 fps
  0.5 fps+refresh  as above, plus the two newest 2 fps samples, added for the
                   question and rolled back afterwards

Both 0.5 fps strategies share one persistent state, so any refresh that leaked
would show up in the plain one. Background sampling never changes. If that state
already holds the newest sample, there is nothing to add and refresh is skipped.
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts.questions import path, questions
from scripts.prefill_chunks import append_group_batch, chunks
from scripts.streamingbench import interval, pairs

FAST, SLOW = 2, .5
STRIDE = int(FAST / SLOW)
STRATEGIES = ("2 fps", "0.5 fps", "0.5 fps+refresh")


def decode(video, count, out):
    """Save the first `count` frames of the fast grid. Runs in its own process."""
    import av
    import numpy as np
    from scripts.streamingbench import decode_grid
    av.logging.set_level(av.logging.FATAL)
    start = time.perf_counter()
    try:
        np.save(out, decode_grid(video, count, FAST)[:count])
    except Exception as e:  # reported by the caller, so one bad file cannot end the run
        return None, f"{type(e).__name__}: {e}"
    return (time.perf_counter() - start) * 1e3, None


def completed_videos(output, mc_only, chunk_size=1):
    done = set()
    if output.exists():
        with output.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("mc_only", False) != mc_only:
                    raise ValueError("cannot mix accuracy-only and generation runs in one file")
                if row.get("chunk_size", 1) != chunk_size:
                    raise ValueError("cannot mix prefill chunk sizes in one file")
                done.add(row["video"])
    return done


def evaluate(items, output, revision_note, fast_only=False, mc_only=False, chunk_size=1):
    if chunk_size < 1 or (chunk_size > 1 and not mc_only):
        raise ValueError("batched prefill requires accuracy-only evaluation")
    fast_only = fast_only or mc_only
    import numpy as np
    import torch
    from accuracy import REVISION, SHORT, Engine, MemorySession, Scorer
    from streamvl.video import latest_samples

    groups = defaultdict(list)
    for q in sorted(items, key=lambda q: q["time"]):
        groups[q["video"]].append(q)
    done = completed_videos(output, mc_only, chunk_size)
    todo = [v for v in sorted(groups) if v not in done]
    output.parent.mkdir(parents=True, exist_ok=True)

    engine = Engine()
    scorer, blind = Scorer(engine), MemorySession(engine)
    asked = 0

    @torch.inference_mode()
    def run(video, qs, grid):
        nonlocal asked
        rows = []

        def write(q, strategy, **fields):
            keep = {k: q[k] for k in ("id", "source", "video", "time", "kind", "task")}
            rows.append({**keep, "options": 1 + len(q["wrong"]), "strategy": strategy, **fields,
                         "right": [c == q["answer"] for c in fields["chosen"]]})

        if not mc_only:  # Only latency measurements need a generation warm-up.
            warm = MemorySession(engine, fps=FAST, max_pairs=1)
            for _ in range(3):
                warm.add_pair(warm.newest + 1, grid[:2])
                warm.ask_memory(SHORT, 8)
        for q in ([] if fast_only else qs):
            write(q, "no video", **scorer.ask(blind, q, q["question"], blind=True))
        blind.state = None

        sessions = {fps: MemorySession(engine, fps=fps, max_pairs=1) for fps in ((FAST,) if fast_only else (FAST, SLOW))}
        spent, counts = {FAST: Counter(), SLOW: Counter()}, {FAST: 0, SLOW: 0}
        for q in qs:
            for fps, session in sessions.items():
                step = int(FAST / fps)
                if chunk_size > 1:
                    for indices in chunks(counts[fps], pairs(q["time"], fps), chunk_size):
                        embeddings = []
                        for index in indices:
                            embedding, timings = session._encode_pair(grid[2*index:2*index+2])
                            embeddings.append(embedding)
                            spent[fps].update(timings)
                        start = time.perf_counter()
                        append_group_batch(session, indices, embeddings)
                        torch.cuda.synchronize()
                        spent[fps]["language"] += (time.perf_counter() - start) * 1e3
                        counts[fps] = indices.stop
                    continue
                while counts[fps] < pairs(q["time"], fps):
                    n = counts[fps]
                    spent[fps].update(session.add_pair(n, grid[[2*n*step, (2*n+1)*step]]))
                    counts[fps] += 1

            def ask(session, **fields):
                prompt = (f"Question time: {q['time']:g} seconds. Latest video pair: "
                          f"{session.latest_stamp}. {q['question']}")
                if mc_only:
                    return dict(mc_only=True, chunk_size=chunk_size, **scorer.ask(session, q, prompt), **fields)
                said = session.ask_memory(prompt + SHORT, 32, clock=False)
                return dict(said=said.text, new_tokens=len(said.token_ids), ttft_ms=said.ttft_ms,
                            complete_ms=said.ttft_ms + sum(said.step_ms), step_ms=said.step_ms,
                            question_tokens=said.counts["prompt_tokens"],
                            **scorer.ask(session, q, prompt), **fields)

            newest = latest_samples(q["time"], FAST)
            asked += 1
            for k in range(1 if fast_only else 3):  # rotate the order, so none is always first after ingest
                strategy = "2 fps" if fast_only else STRATEGIES[(asked + k) % 3]
                fps = FAST if strategy == "2 fps" else SLOW
                session = sessions[fps]
                last = (2 * counts[fps] - 1) / fps
                linear, full = session.state.tensors()
                common = dict(pair_count=counts[fps], history_tokens=session.state.length,
                              ingest_ms=dict(spent[fps]), kv_bytes=sum(t.nbytes for t in full),
                              linear_state_bytes=sum(t.nbytes for t in linear))
                if strategy != "0.5 fps+refresh":
                    write(q, strategy, **ask(session, last_sample=last), **common)
                elif newest[1] / FAST <= last:
                    write(q, strategy, **ask(session, last_sample=last), **common,
                          refresh_ms=None, refresh_tokens=0)
                else:
                    times = tuple(i / FAST for i in newest)
                    with session.refreshed(times, grid[list(newest)], q["time"]) as timings:
                        extra = session.state.length - common["history_tokens"]
                        before = {k: v for k, v in timings.items()}
                        fields = ask(session, last_sample=times[1])
                    added = sum(before.values())
                    fields["ttft_ms"] += added
                    fields["complete_ms"] += added
                    write(q, strategy, **fields, **common, refresh_ms=dict(timings),
                          refresh_tokens=extra)
        with output.open("a") as f:  # whole videos only, so an interrupted run can resume
            f.write("".join(json.dumps({**r, "revision": REVISION, "commit": revision_note}) + "\n"
                            for r in rows))

    # Decoding runs ahead in other processes and passes frames through shared memory.
    failed, begun = {}, time.time()
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="streamvl-") as shm, \
            ProcessPoolExecutor(4) as pool:
        waiting = {}
        for i, video in enumerate(todo):
            for j in range(i, min(i + 5, len(todo))):
                if j not in waiting:
                    qs = groups[todo[j]]
                    need = latest_samples(qs[-1]["time"], FAST)[1] + 1
                    waiting[j] = pool.submit(decode, str(path(qs[0])), need, f"{shm}/{j}.npy")
            _, error = waiting[i].result()
            if error:
                if fast_only:
                    raise RuntimeError(f"{video}: {error}")
                failed[video] = error
                print(f"SKIPPED {video}: {error}", flush=True)
                continue
            run(video, groups[video], np.load(f"{shm}/{i}.npy"))
            os.unlink(f"{shm}/{i}.npy")
            print(f"{i+1}/{len(todo)} {(time.time()-begun)/60:.1f} min {video}", flush=True)
    if failed:
        print(f"{len(failed)} videos skipped:", json.dumps(failed, indent=1))


def compare(rows, a, b):
    """Mean of a - b in points per question, with a 95% interval over videos."""
    diffs = defaultdict(list)
    for r in rows:
        diffs[r[a]["source"], r[a]["video"]].append(r[a]["score"] - r[b]["score"])
    mean = statistics.mean(d for v in diffs.values() for d in v)
    low, high = interval(diffs)
    return f"{mean*100:+5.1f} ({low*100:+5.1f} to {high*100:+5.1f})"


def summary(files):
    table = defaultdict(dict)
    for file in files:
        for line in file.open():
            r = json.loads(line)
            table[r["id"]][r["strategy"]] = r
    rows, order = list(table.values()), ("no video", *STRATEGIES)
    if any(set(r) != set(order) for r in rows):
        raise ValueError("some questions are missing a strategy")
    of = lambda key, value: [r for r in rows if r["2 fps"][key] == value]
    slow, fresh, fast = "0.5 fps", "0.5 fps+refresh", "2 fps"
    age = lambda r: r[slow]["time"] - r[slow]["last_sample"]

    print("accuracy; differences are points with a 95% bootstrap interval over videos")
    print(f"{'':<30}{'n':>5}{'videos':>7}{'chance':>8}" + "".join(f"{s:>16}" for s in order)
          + f"{'refresh - 0.5 fps':>25}{'refresh - 2 fps':>25}{'0.5 fps - 2 fps':>25}")

    def line(name, subset):
        if not subset:
            return
        cells = "".join(f"{statistics.mean(r[s]['score'] for r in subset):>16.1%}" for s in order)
        chance = statistics.mean(1 / r[fast]["options"] for r in subset)
        videos = len({(r[fast]["source"], r[fast]["video"]) for r in subset})
        print(f"{name:<30}{len(subset):>5}{videos:>7}{chance:>8.1%}{cells}"
              + "".join(f"{compare(subset, a, b):>25}"
                        for a, b in ((fresh, slow), (fresh, fast), (slow, fast))))

    for source in sorted({r[fast]["source"] for r in rows}):
        part = of("source", source)
        line(f"{source}: all", part)
        for kind in ("current", "recall"):
            chosen = [r for r in part if r[fast]["kind"] == kind]
            line(f"  {kind}", chosen)
            for task, _ in Counter(r[fast]["task"] for r in chosen).most_common():
                line(f"    {task}", [r for r in chosen if r[fast]["task"] == task])
    line("everything", rows)
    print("\nby age of the newest 0.5 fps sample when asked")
    for low, high in ((0, 1), (1, 2), (2, 3), (3, 5)):
        line(f"  over {low} to {high} s", [r for r in rows if low < age(r) <= high])
    print("\nby history length when asked")
    for low, high in ((0, 60), (60, 240), (240, 1080)):
        line(f"  over {low} to {high} s", [r for r in rows if low < r[fast]["time"] <= high])
    changed = [(r[fresh]["score"] - r[slow]["score"]) for r in rows]
    print(f"\nrefresh vs 0.5 fps: better on {sum(c > 0 for c in changed)} questions, "
          f"worse on {sum(c < 0 for c in changed)}, same on {sum(c == 0 for c in changed)}; "
          f"skipped as already fresh on {sum(r[fresh]['refresh_ms'] is None for r in rows)}")

    p95 = lambda x: sorted(x)[round(.95 * (len(x) - 1))]
    print(f"\n{'cost':<17}{'TTFT ms':>9}{'p95':>8}{'complete':>10}{'p95':>8}{'tokens':>8}"
          f"{'ingest ms/s':>13}{'visual tok/s':>14}{'KV MB/min':>11}{'max KV GB':>11}")
    for s in STRATEGIES:
        final = {}
        for r in rows:
            r = r[s]
            key = r["source"], r["video"]
            if r["time"] >= final.get(key, r)["time"]:
                final[key] = r
        span = sum(r["time"] for r in final.values())
        first, whole = [r[s]["ttft_ms"] for r in rows], [r[s]["complete_ms"] for r in rows]
        print(f"{s:<17}{statistics.median(first):>9.1f}{p95(first):>8.1f}"
              f"{statistics.median(whole):>10.0f}{p95(whole):>8.0f}"
              f"{statistics.median(r[s]['new_tokens'] for r in rows):>8.0f}"
              f"{sum(sum(r['ingest_ms'].values()) for r in final.values())/span:>13.1f}"
              f"{sum(r['pair_count']*220 for r in final.values())/span:>14.0f}"
              f"{sum(r['kv_bytes'] for r in final.values())/span*60/1e6:>11.0f}"
              f"{max(r['kv_bytes'] for r in final.values())/1e9:>11.2f}")
    used = [r[fresh] for r in rows if r[fresh]["refresh_ms"]]
    print("\nper refresh, median ms: " + ", ".join(
        f"{k} {statistics.median(r['refresh_ms'][k] for r in used):.2f}"
        for k in used[0]["refresh_ms"])
        + f"; {statistics.median(r['refresh_tokens'] for r in used):.0f} temporary tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("source", nargs="?", choices=("sb201", "sb101", "ovo"))
    p.add_argument("--out", type=Path, help="appended to, one video at a time; rerun to resume")
    p.add_argument("--limit", type=int, help="only the first N videos")
    p.add_argument("--fast-only", action="store_true", help="only the unmodified 2 fps reference")
    p.add_argument("--mc-only", action="store_true",
                   help="2 fps multiple-choice accuracy only, without free-form answers or latency measurements")
    p.add_argument("--chunk-size", type=int, default=1,
                   help="max pair groups per language prefill (experimental, requires --mc-only above 1)")
    p.add_argument("--summarize", type=Path, nargs="+")
    a = p.parse_args()
    if a.chunk_size < 1 or (a.chunk_size > 1 and not a.mc_only):
        p.error("use positive --chunk-size and --mc-only for batched prefill")
    if a.mc_only:
        if a.summarize:
            p.error("--summarize requires generation timing data")
        a.fast_only = True
    if a.summarize:
        return summary(a.summarize)
    if not a.source or not a.out:
        p.error("give a source and --out, or --summarize")
    items = questions(a.source)
    if a.limit:
        keep = sorted({q["video"] for q in items})[:a.limit]
        items = [q for q in items if q["video"] in keep]
    missing = {str(path(q)) for q in items if not path(q).is_file()}
    if missing:
        p.error(f"{len(missing)} videos not downloaded, e.g. {min(missing)}")
    import subprocess
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True,
                            text=True, cwd=ROOT).stdout.strip()
    evaluate(items, a.out, os.environ.get("STREAMVL_COMMIT") or commit, a.fast_only, a.mc_only, a.chunk_size)
    if a.fast_only:
        rows = [json.loads(line) for line in a.out.read_text().splitlines()]
        if (sorted(r["id"] for r in rows) != sorted(q["id"] for q in items)
                or any(r["strategy"] != "2 fps" or ("said" in r) == a.mc_only for r in rows)):
            raise ValueError("incomplete or inconsistent 2 fps reference")
        if a.mc_only:
            print(f"2 fps MC accuracy: {statistics.mean(r['score'] for r in rows):.2%} ({len(rows)} questions)")
    else:
        summary([a.out])


if __name__ == "__main__":
    main()
