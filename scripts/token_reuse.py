"""How stale can visual tokens get before answers suffer? See docs/studies/token-reuse.md.

Research harness, separate from the engine. Each pair is encoded once. A policy
then rebuilds the stream causally: at every one of the 220 positions it keeps
the token it last delivered or takes the fresh one. The language model gets the
same number of tokens in the same order with the same timestamps and positions.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import torch
import torch.nn.functional as F
from scripts.prefill_chunks import DEFAULT_PREFILL, check_size, offline_size, chunks, append_group_batch

THRESHOLDS = (.99, .95, .90, .80)
SEEDS = (0, 1, 2)
OFF, FIRST, HOLD = "reuse off", "first group only", "every 2nd group"
cosine_name = "cosine {:.2f}".format
random_name = "random {:.2f} seed {}".format


# ---- policies: (step, delivered group, fresh group) -> bool mask of positions to reuse

def by_cosine(threshold):
    return lambda t, kept, fresh: F.cosine_similarity(kept.float(), fresh.float(), dim=-1) > threshold


def by_chance(counts, *key):
    """Reuse counts[t] random positions, repeatable for the same key."""
    digest = hashlib.sha256(":".join(map(str, key)).encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)

    def choose(t, kept, fresh):
        mask = torch.zeros(len(fresh), dtype=torch.bool)
        mask[torch.randperm(len(fresh), generator=rng)[:counts[t]]] = True
        return mask.to(fresh.device)
    return choose


def always(t, kept, fresh):
    return torch.ones(len(fresh), dtype=torch.bool, device=fresh.device)


def every_other(t, kept, fresh):
    """Deliver groups 0, 2, 4... whole and repeat each once."""
    return torch.full((len(fresh),), t % 2 == 1, device=fresh.device)


def rebuild(fresh, choose):
    """Causally rebuild groups shaped (time, positions, width). The first is always fresh."""
    kept = fresh[0]
    groups, masks = [kept], [torch.zeros(fresh.shape[1], dtype=torch.bool, device=fresh.device)]
    for t in range(1, len(fresh)):
        mask = choose(t, kept, fresh[t])
        kept = torch.where(mask[:, None], kept, fresh[t])
        groups.append(kept)
        masks.append(mask)
    return torch.stack(groups), torch.stack(masks)


# ---- measurements

def token_ages(masks):
    """Groups since each delivered token was encoded. Zero means fresh."""
    age, ages = torch.zeros_like(masks[0], dtype=torch.long), []
    for mask in masks:
        age = torch.where(mask, age + 1, 0)
        ages.append(age)
    return torch.stack(ages)


def stale_runs(ages):
    """Lengths of unbroken reuse at a position: (ended by a fresh token, cut off by the end)."""
    ended = ages[:-1][(ages[1:] == 0) & (ages[:-1] > 0)]
    return Counter(ended.tolist()), Counter(ages[-1][ages[-1] > 0].tolist())


def sent_bytes(masks, width):
    """Bytes per group: raw BF16 fresh tokens, plus one bit per position after the first group."""
    fresh = (~masks).sum(1) * width * 2
    fresh[1:] += (masks.shape[1] + 7) // 8
    return fresh


def errors(rebuilt, fresh):
    a, b = rebuilt.float(), fresh.float()
    relative = (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)
    return relative, F.cosine_similarity(a, b, dim=-1)


# ---- evaluation

# policy set -> (reuse off?, thresholds, {threshold: random seeds}, whole-group controls)
POLICIES = {
    "pilot": (True, THRESHOLDS, {t: SEEDS for t in THRESHOLDS}, {FIRST: always}),
    "confirm": (False, (.90, .80), {.80: (0,)}, {HOLD: every_other}),
    "off": (True, (), {}, {}),
}


def plan(fresh, video, policies="pilot"):
    """Every distinct stream for one video, built one at a time: (name, rebuilt, masks)."""
    off, thresholds, seeds, controls = POLICIES[policies]
    if off:
        yield OFF, *rebuild(fresh, by_cosine(float("inf")))
    for threshold in thresholds:
        rebuilt, masks = rebuild(fresh, by_cosine(threshold))
        counts = masks.sum(1).tolist()
        yield cosine_name(threshold), rebuilt, masks
        for seed in seeds.get(threshold, ()):
            yield random_name(threshold, seed), *rebuild(
                fresh, by_chance(counts, seed, video, threshold))
    for name, choose in controls.items():
        yield name, *rebuild(fresh, choose)


def evaluate(items, output, note, policies, *, timer=None, engine=None, prefill_groups=DEFAULT_PREFILL):
    import numpy as np
    from accuracy import REVISION, SHORT, Engine, MemorySession, Scorer
    from refresh_eval import decode
    from scripts.questions import path
    from scripts.streamingbench import pairs
    from streamvl.video import latest_samples

    groups = defaultdict(list)
    for q in sorted(items, key=lambda q: q["time"]):
        groups[q["video"]].append(q)
    prefill_groups = offline_size(prefill_groups)
    done = set()
    if output.exists():
        with output.open() as f:
            for row in map(json.loads, f):
                check_size(row, prefill_groups)
                done.add(row["video"])
    todo = [v for v in sorted(groups) if v not in done]
    output.parent.mkdir(parents=True, exist_ok=True)
    if engine is None:
        engine = Engine()
    scorer = Scorer(engine)

    @torch.inference_mode()
    def run(video, qs, frames):
        encoder = MemorySession(engine, fps=2, max_pairs=1)
        total = pairs(qs[-1]["time"], 2)
        def encode(n):
            embedding, timings = encoder._encode_pair(frames[2*n:2*n+2])
            if timer:
                timer.encode(timings)
            return embedding

        fresh = torch.stack([encode(n) for n in range(total)])
        if timer:
            timer.mark("encode_wall", drain=True)
        lines = []

        def answer(name, stream, checks):
            """Only append complete groups available at the current question."""
            session = MemorySession(engine, fps=2, max_pairs=1)
            session.grid, seen, answers = encoder.grid, 0, []
            if timer:
                timer.mark("session_setup", drain=True)
            for q in qs:
                target = pairs(q["time"], 2)
                if prefill_groups > 1:
                    for indices in chunks(seen, target, prefill_groups):
                        embeddings = list(stream[indices.start:indices.stop].unbind(0))
                        append_group_batch(session, indices, embeddings)
                        seen = indices.stop
                while seen < target:
                    session.newest = seen
                    session.pairs = {seen: stream[seen]}
                    session._remember([seen])
                    seen += 1
                if timer:
                    timer.mark("prefill_host")
                    timer.mark("prefill_drain", drain=True)
                prompt = (f"Question time: {q['time']:g} seconds. Latest video pair: "
                          f"{session.latest_stamp}. {q['question']}")
                got = scorer.ask(session, q, prompt)
                if timer:
                    timer.mark("qa", drain=True)
                row = {k: q[k] for k in ("id", "source", "video", "time", "kind", "task")}
                row.update(policy=name, score=got["score"], letter_logits=got["letter_logits"],
                           right=[c == q["answer"] for c in got["chosen"]], groups=seen, **checks(seen))
                if name == OFF and prefill_groups == 1:  # free-form text, only to compare with the recorded baseline
                    row["said"] = session.ask_memory(prompt + SHORT, 32, clock=False).text
                answers.append(row)
                if timer:
                    timer.mark("diagnostics", drain=True)
            return answers

        for name, rebuilt, masks in plan(fresh, video, policies):
            if timer:
                timer.mark("policy", drain=True)
            if name == OFF and not torch.equal(rebuilt, fresh):
                raise AssertionError("turning reuse off must return the encoder's own output")
            torch.cuda.empty_cache()  # two shards share one GPU
            if timer:
                timer.mark("empty_cache", drain=True)
            ages, sent = token_ages(masks), sent_bytes(masks, fresh.shape[2])
            relative, cos = errors(rebuilt, fresh)
            checks = lambda n: dict(
                reused=masks[:n].float().mean().item(), sent=int(sent[:n].sum()),
                relative_l2=relative[:n].mean().item(), newest_reused=masks[n-1].float().mean().item(),
                newest_age=ages[n-1].float().mean().item(), newest_max_age=int(ages[n-1].max()))
            if timer:
                timer.mark("diagnostics", drain=True)
            answers = answer(name, rebuilt, checks)
            ended, cut = stale_runs(ages)
            lines += [{"type": "answer", **a} for a in answers]
            lines.append(dict(
                type="stream", video=video, policy=name, groups=total,
                reused_per_group=masks.sum(1).tolist(), sent=int(sent.sum()),
                raw=fresh.nelement() * 2, relative_l2=[round(x, 5) for x in relative.tolist()],
                cosine=[round(x, 5) for x in cos.mean(1).tolist()], worst_cosine=cos.min().item(),
                ages=Counter(ages.flatten().tolist()), runs_ended=ended, runs_cut=cut,
                position_reused=masks.sum(0).tolist(), position_max_age=ages.max(0).values.tolist()))
            if timer:
                timer.mark("diagnostics", drain=True)
        if prefill_groups != 1:
            for line in lines:
                line["prefill_groups"] = prefill_groups
        with output.open("a") as f:  # whole videos only, so an interrupted run can resume
            f.write("".join(json.dumps({**l, "revision": REVISION, "commit": note}) + "\n"
                            for l in lines))

        if timer:
            timer.mark("write")

    begun = time.time()
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="streamvl-") as shm, \
            ProcessPoolExecutor(3) as pool:
        waiting = {}
        for i, video in enumerate(todo):
            if timer:
                timer.start()
            for j in range(i, min(i + 3, len(todo))):
                if j not in waiting:
                    qs = groups[todo[j]]
                    waiting[j] = pool.submit(decode, str(path(qs[0])),
                                             latest_samples(qs[-1]["time"], 2)[1] + 1, f"{shm}/{j}.npy")
            if timer:
                timer.mark("schedule")
            decode_ms, error = waiting[i].result()
            if timer:
                timer.mark("decode_wait")
            if error:
                raise RuntimeError(f"{video}: {error}")
            frames = np.load(f"{shm}/{i}.npy")
            if timer:
                timer.mark("load_frames")
            run(video, groups[video], frames)
            del frames
            os.unlink(f"{shm}/{i}.npy")
            if timer:
                timer.finish(video, pairs(groups[video][-1]["time"], 2), len(groups[video]), decode_ms)
            print(f"{i+1}/{len(todo)} {(time.time()-begun)/60:.1f} min {video}", flush=True)


def validate(output, recorded):
    """Compare "reuse off" with the 2 fps rows an earlier harness recorded. Exact, not approximate."""
    old = {r["id"]: r for r in map(json.loads, recorded.open()) if r["strategy"] == "2 fps"}
    new = [r for r in map(json.loads, output.open()) if r.get("policy") == OFF and r["type"] == "answer"]
    if not new:
        raise SystemExit("no reuse-off rows")
    if os.environ.get("STREAMVL_COMMIT") and sorted(r["id"] for r in new) != sorted(old):
        raise SystemExit("sample question IDs differ from reference")
    size = check_size(new[0])
    for row in [*new, *old.values()]:
        check_size(row, size)
    keys = ["right", "letter_logits", "score"]
    if not all(r.get("mc_only", False) for r in old.values()):
        keys.append("said")
    for key in keys:
        bad = [r["id"] for r in new if r[key] != old[r["id"]][key]]
        print(f"{key}: {len(new)-len(bad)}/{len(new)} questions identical", bad[:5])
        if bad:
            raise SystemExit("reuse off does not reproduce the baseline")


@torch.inference_mode()
def overhead(repeats=2000):
    """Time only the policy, on synthetic groups of the real size with half the tokens reused."""
    torch.manual_seed(0)
    kept = torch.randn(220, 2560, dtype=torch.bfloat16, device="cuda")
    fresh = kept.clone()
    fresh[::2] = torch.randn_like(fresh[::2])
    out = {}

    def timed(name, step):
        for _ in range(200):
            step()
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1e3)
        times.sort()
        out[name] = dict(median_ms=times[repeats // 2], p95_ms=times[int(repeats * .95)])

    choose, chance = by_cosine(.9), by_chance([110], "overhead")
    timed("cosine: compare, choose and merge",
          lambda: torch.where(choose(0, kept, fresh)[:, None], kept, fresh))
    timed("cosine: also gather fresh tokens and copy them and the mask to the CPU",
          lambda: (lambda m: (torch.where(m[:, None], kept, fresh), fresh[~m].cpu(), m.cpu()))(
              choose(0, kept, fresh)))
    timed("random: choose and merge",
          lambda: torch.where(chance(0, kept, fresh)[:, None], kept, fresh))
    timed("synchronize only", lambda: None)
    out["state_bytes"] = kept.nbytes
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("source", nargs="?", default="sb201", choices=("sb201", "sb101", "ovo"))
    p.add_argument("--prefill-groups", type=int, choices=(1, 4), default=DEFAULT_PREFILL,
                   help="maximum groups per offline LM append, stopping at each question")
    p.add_argument("--policies", choices=POLICIES, default="pilot")
    p.add_argument("--out", type=Path, default=ROOT / "results/token-reuse.jsonl",
                   help="appended to, one video at a time; rerun to resume")
    p.add_argument("--limit", type=int, help="only the first N videos")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"),
                   help="only every Nth video, starting at I; give each shard its own --out")
    p.add_argument("--validate", type=Path, metavar="BASELINE", help="only compare with recorded rows")
    p.add_argument("--overhead", type=Path, metavar="JSON", help="only time the policy")
    a = p.parse_args()
    if a.validate:
        return validate(a.out, a.validate)
    if a.overhead:
        a.overhead.write_text(json.dumps(overhead(), indent=1) + "\n")
        return print(a.overhead.read_text())
    from scripts.questions import questions
    items = questions(a.source)  # development questions only; held-out ones are never loaded
    keep = sorted({q["video"] for q in items})[:a.limit][a.shard[0]::a.shard[1]]
    items = [q for q in items if q["video"] in keep]
    note = os.environ.get("STREAMVL_COMMIT") or subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip()
    evaluate(items, a.out, note, a.policies, prefill_groups=a.prefill_groups)


if __name__ == "__main__":
    main()
