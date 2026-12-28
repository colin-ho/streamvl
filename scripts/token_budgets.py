"""Accuracy and prefill time with fewer visual tokens, on the 1,151 questions. See modal_runs/modal_token_budgets.py.

Every arm replays the same visual embeddings through the language model:
  keep220 to keep11  that many random tokens per frame pair, after the first pair
  cosine             drops tokens more than 0.80 similar to the last one kept in that position
  random             drops as many tokens per pair as cosine does, at random positions

The original sweep's code for the keepN arms was lost. They are rebuilt here from the recorded
settings, with the rule sampling.py uses to choose positions, because the original ones weren't recorded.
"""
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic, perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.common import OUT, TARGET, VISUAL, batches, by_video, kept, prompt, reference, save, say
from scripts.questions import path, questions
from scripts.streamingbench import decode_grid, pairs

ARMS = ("keep220", "keep165", "keep124", "keep88", "keep55", "keep22", "keep11", "cosine", "random")
THRESHOLD = .80
WORKERS = 4


def plan():
    """The questions by video, and each worker's videos: longest first, after one short one."""
    groups = by_video(reference().values())
    parts, work = [[] for _ in range(WORKERS)], [0] * WORKERS
    for v in sorted(groups, key=lambda v: (-groups[v][-1]["pair_count"], v)):
        i = work.index(min(work))
        parts[i].append(v)
        work[i] += groups[v][-1]["pair_count"]
    return groups, [[p[-1], *p[:-1]] for p in parts]


def random_positions(video):
    """Pick that many random positions per pair, in a sequence fixed by the video."""
    import torch
    digest = hashlib.sha256(f"0:{video}:{THRESHOLD}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)

    def keep_mask(dropped):
        mask = torch.ones(VISUAL, dtype=torch.bool)
        mask[torch.randperm(VISUAL, generator=rng)[:dropped]] = False
        return mask
    return keep_mask


def similar(features, start, stop, last):
    """Keep masks for pairs [start, stop), and the last token kept in each position."""
    import torch
    import torch.nn.functional as F
    masks = []
    for x in features[start:stop]:
        drop = (torch.zeros(len(x), dtype=torch.bool, device=x.device) if last is None else
                F.cosine_similarity(last.float(), x.float(), dim=-1) > THRESHOLD)
        last = x if last is None else torch.where(drop[:, None], last, x)
        masks.append(~drop)
    return torch.stack(masks).cpu(), last


def barrier():
    import torch
    torch.cuda.synchronize()
    return perf_counter()


def encode(engine, qs):
    from streamvl.memory import MemorySession
    encoder, n = MemorySession(engine, fps=2, max_pairs=1), pairs(qs[-1]["time"], 2)
    start = barrier()
    frames = decode_grid(path(qs[0]), 2 * n, 2)
    decoded = barrier()
    features = [encoder._encode_pair(frames[2 * i:2 * i + 2])[0] for i in range(n)]
    encoded = barrier()
    if any(len(x) != VISUAL for x in features):
        raise ValueError("unexpected visual grid")
    return features, encoder.grid, decoded - start, encoded - decoded


def trial(engine, scorer, qs, features, grid, arm):
    """Answer every question about one video with one arm, timing selection and prefill."""
    from contextlib import nullcontext
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from streamvl.memory import MemorySession
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    began = barrier()
    s = MemorySession(engine, fps=2, max_pairs=1)
    s.grid, last = grid, None
    at_random = random_positions(qs[0]["video"])
    calls, answers, counts, select, append = [], [], [], 0., 0.
    for q in qs:
        begin, stop, start = s.newest + 1, pairs(q["time"], 2), barrier()
        masks = None
        if arm in ("cosine", "random") and stop > begin:
            masks, last = similar(features, begin, stop, last)
            if arm == "random":
                masks = torch.stack([m if begin + i == 0 else at_random(int((~m).sum()))
                                     for i, m in enumerate(masks)])
        elif arm.startswith("keep") and arm != "keep220" and stop > begin:
            masks = torch.zeros(stop - begin, VISUAL, dtype=torch.bool)
            for i in range(begin, stop):
                masks[i - begin, kept(i, int(arm[4:]), f"0:{qs[0]['video']}")] = True
        new = [VISUAL] * (stop - begin) if masks is None else masks.sum(1).tolist()
        counts.extend(new)
        ready = barrier()
        select += ready - start
        for ix in batches(begin, new, TARGET):
            length = s.state.length
            with nullcontext() if length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                s._append([s.stamp(i) for i in ix], features[ix.start:ix.stop],
                          keep_visual=None if masks is None else masks[ix.start - begin:ix.stop - begin])
            s.newest, now = ix.stop - 1, barrier()
            calls.append([len(ix), sum(counts[ix.start:ix.stop]), s.state.length - length,
                          round((now - ready) * 1e3, 3)])
            append += now - ready
            ready = now
        got = scorer.ask(s, q, prompt(q, s.latest_stamp))
        answers.append([q["id"], stop, s.state.length, s.state.next_position, got["score"],
                        [a.index(max(a)) for a in got["letter_logits"]]])
    seconds = barrier() - began
    return dict(name=arm, select=select, append=append, seconds=seconds,
                peak=torch.cuda.max_memory_allocated(), kv=sum(x.nbytes for x in s.state.tensors()[1]),
                counts=counts, calls=calls, answers=answers)


def verify(row, qs):
    """Raise unless every arm saw the right pairs and tokens, and its scores follow from its choices."""
    if row["video"] != qs[0]["video"]:
        raise ValueError("wrong video")
    for arm, r in row["runs"].items():
        counts, calls, seen, length = r["counts"], iter(r["calls"]), 0, 0
        if counts[0] != VISUAL or any(not 0 <= c <= VISUAL for c in counts):
            raise ValueError(f"{arm}: invalid visual counts")
        if arm.startswith("keep") and set(counts[1:]) - {int(arm[4:])}:
            raise ValueError(f"{arm}: wrong token budget")
        for (ident, stop, tokens, _, score, choices), q in zip(r["answers"], qs, strict=True):
            for ix in batches(seen, counts[seen:stop], TARGET):
                call = next(calls, (None,) * 3)
                if list(call[:2]) != [len(ix), sum(counts[ix.start:ix.stop])]:
                    raise ValueError(f"{arm}: wrong batch at {ident}")
                length += call[2]
            seen, n = stop, q["options"]
            if (ident != q["id"] or stop != q["pair_count"] or tokens != length or
                    tokens != q["history_tokens"] - VISUAL * stop + sum(counts[:stop])):
                raise ValueError(f"{arm}: wrong history at {ident}")
            if len(choices) != n or score != sum(c == -j % n for j, c in enumerate(choices)) / n:
                raise ValueError(f"{arm}: wrong score at {ident}")
        if seen != len(counts) or next(calls, None) is not None:
            raise ValueError(f"{arm}: pairs after the last question")
    runs = row["runs"]
    if {"cosine", "random"} <= set(runs) and runs["cosine"]["counts"] != runs["random"]["counts"]:
        raise ValueError("random and cosine dropped different amounts")


def worker(index, arms, out, smoke):
    import torch
    from scripts.scoring import Scorer
    from streamvl.engine import REVISION, Engine
    if set(arms) - set(ARMS):
        raise ValueError(f"unknown arms {arms}")
    groups, parts = plan()
    engine, items = Engine(), by_video(questions("sb101") + questions("ovo"))
    scorer, start = Scorer(engine), monotonic()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    with torch.inference_mode():
        features, grid, _, _ = encode(engine, items["101"][:1])
        for arm in arms:
            trial(engine, scorer, items["101"][:1], features, grid, arm)
        say("WARM")
        for i, v in enumerate(parts[index][:2] if smoke else parts[index]):
            file = out / str(index) / f"{i:03}.json"
            if file.exists():
                verify(json.loads(file.read_text()), groups[v])
                continue
            features, grid, decode, vision = encode(engine, items[v])
            turn = (i + index) % len(arms)
            row = dict(video=v, model=REVISION, device=torch.cuda.get_device_name(), target=TARGET,
                       decode=decode, vision=vision,
                       runs={a: trial(engine, scorer, items[v], features, grid, a)
                             for a in (*arms[turn:], *arms[:turn])})
            verify(row, groups[v])
            save(file, row)
            say(f"VIDEO {i + 1}/{len(parts[index])} {(monotonic() - start) / 60:.1f} min",
                {a: round(sum(x[4] for x in r["answers"]) / len(r["answers"]), 2) for a, r in row["runs"].items()})
    say("DONE worker", index)


if __name__ == "__main__":
    name, index, arms, *rest = sys.argv[1:]
    worker(int(index), ARMS if arms == "all" else tuple(arms.split(",")), OUT / name, rest == ["smoke"])
