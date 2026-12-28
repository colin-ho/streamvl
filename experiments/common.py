"""Shared by the experiments: loading, prefilling history, multiple-choice scoring and saving."""
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamvl.engine import Engine
from streamvl.session import LanguageState
from streamvl.video import latest_samples, stream_pairs

OUT = Path(os.environ.get("STREAMVL_OUT", ROOT / "out"))
RESULTS = ROOT / "results"
FULL = (640, 352)
VISUAL = 220  # visual tokens per frame pair at that size
TARGET = 3520  # visual tokens per call when prefilling recorded video
CLIPS = ("135", "201", "309")  # OVO-Bench clips of at least a minute
LONGER = ROOT / "data/ovo/videos/AutoEvalMetaData/44.mp4"  # 1,216 s
QUESTION = "Describe what is happening in the latest frames in one short sentence."
LETTERS = "ABCDE"

began = time.perf_counter()


def say(*a):
    print(f"[{time.perf_counter() - began:7.1f}s]", *a, flush=True)


def save(file, row):
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    part.write_text(json.dumps(row, allow_nan=False) + "\n")
    part.replace(file)


def recorded(source):
    """{name: result} from a run's folder, or from the one file in results/ that a run was packed into."""
    if source.is_file():
        return json.loads(source.read_text())
    return {str(f.relative_to(source).with_suffix("")): json.loads(f.read_text())
            for f in sorted(source.rglob("*.json"))}


def pack(name, folders):
    """Join finished run folders into results/<name>."""
    save(RESULTS / name, {k: v for f in folders for k, v in recorded(Path(f)).items()})


def clip_path(clip):
    found = sorted((ROOT / "data/ovo/videos").rglob(f"{clip}.mp4"))
    if len(found) != 1:
        raise ValueError(f"{clip}: {found}")
    return found[0]


# ---- splitting work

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


# ---- statistics

@cache
def resamples(videos, draws):
    rng = random.Random(0)
    return np.array([rng.choices(range(videos), k=videos) for _ in range(draws)], dtype=np.int32)


def interval(rows, draws=20000):
    """Mean of d, with a 95% interval from resampling whole videos. rows: (video, d)."""
    groups = defaultdict(list)
    for v, d in rows:
        groups[v].append(d)
    sums, sizes, pick = np.array([sum(g) for g in groups.values()]), np.array([len(g) for g in groups.values()]), \
        resamples(len(groups), draws)
    means = np.sort(sums[pick].sum(1) / sizes[pick].sum(1))
    return [round(100 * float(x), 2) for x in (sums.sum() / sizes.sum(), means[int(.025 * draws)], means[int(.975 * draws)])]


# ---- frames

def pairs(at, fps):
    """Whole frame pairs sampled strictly before `at` seconds."""
    return math.ceil(at * fps) // 2


def decode(file, count, size, fps, out):
    """Save the first `count` frames of the `fps` grid at `size`, and time it. Runs in its own process."""
    start = time.perf_counter()
    source = stream_pairs(file, fps=fps, width=size[0], height=size[1])
    got = [f for _, (_, f) in zip(range(math.ceil(count / 2)), source)]
    source.close()
    if len(got) * 2 < count:
        raise ValueError(f"{file} ends before frame {count}")
    np.save(out, np.concatenate(got))
    return time.perf_counter() - start


def frames_ahead(jobs, fps=2, workers=3, ahead=2):
    """Yield ({size: frames}, decoding seconds) per job (file, count, sizes), decoding the next jobs meanwhile."""
    with tempfile.TemporaryDirectory() as folder, \
            ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        waiting = {}
        for i in range(len(jobs)):
            for j in range(i, min(i + 1 + ahead, len(jobs))):
                if j not in waiting:
                    file, count, sizes = jobs[j]
                    names = {s: f"{folder}/{j}-{s[0]}.npy" for s in sizes}
                    waiting[j] = {s: (pool.submit(decode, str(file), count, s, fps, n), n) for s, n in names.items()}
            frames, spent = {}, 0
            for s, (task, name) in waiting.pop(i).items():
                spent += task.result()
                frames[s] = np.load(name)
                os.unlink(name)
            yield frames, spent


def needed(at):
    """Frames of the 2 fps grid a question at `at` may use, counting the newest sample."""
    return latest_samples(at, 2)[1] + 1


# ---- the model

def flash_only():
    """cuDNN rebuilds its attention kernel for every new length, so never let SDPA pick it."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def load(flash=True):
    if flash:
        flash_only()
    engine = Engine()
    say("MODEL", torch.cuda.get_device_name(), torch.__version__)
    return engine


def now():
    """Host time once the GPU is idle."""
    torch.cuda.synchronize()
    return time.perf_counter()


def kept(index, count, seed=0):
    """Sorted token positions to keep. The first pair is whole; budgets are nested."""
    if index == 0 or count == VISUAL:
        return list(range(VISUAL))
    order = list(range(VISUAL))
    random.Random(f"{seed}:{index}").shuffle(order)
    return sorted(order[:count])


def keep_masks(pairs, count, seed=0):
    """One row per pair, true where a token is kept. None keeps every token."""
    if count == VISUAL or not len(pairs):
        return None
    masks = torch.zeros(len(pairs), VISUAL, dtype=torch.bool)
    for row, pair in zip(masks, pairs):
        row[kept(pair, count, seed)] = True
    return masks


def batches(counts, target=TARGET):
    """Ranges of pairs, each ending once it holds `target` visual tokens, or at the last pair."""
    left = running = 0
    for stop, count in enumerate(counts, 1):
        running += count
        if running >= target or stop == len(counts):
            yield range(left, stop)
            left, running = stop, 0


def feed(session, features, wanted, masks=None):
    """Append the pairs in `wanted`, several per call. `features[i]` is pair i."""
    counts = [len(features[i]) for i in wanted] if masks is None else masks.sum(1).tolist()
    for ix in batches(counts):
        with nullcontext() if session.state.length else sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            session._append([session.stamp(wanted[i]) for i in ix], [features[wanted[i]].to("cuda") for i in ix],
                            keep_visual=None if masks is None else masks[ix.start:ix.stop])
        session.newest = wanted[ix.stop - 1]


# ---- scoring

def prompt(q, stamp):
    return f"Question time: {q['time']:g} seconds. Latest video pair: {stamp}. {q['question']}"


def rotations(item):
    """Yield (prompt text listing the options, index of the right letter, options in order)."""
    options = [item["answer"], *item["wrong"]]
    for shift in range(len(options)):
        order = options[shift:] + options[:shift]
        lines = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, order))
        yield f"\n{lines}\nAnswer with the letter only.", order.index(item["answer"]), order


class Scorer:
    """A question is asked once per option, with the options rotated so a preference for one
    letter can't help. The answer is the most likely letter."""

    def __init__(self, engine):
        self.engine = engine
        tokenizer = engine.processor.tokenizer
        self.encode = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"]
        self.letters = torch.tensor([i for l in LETTERS for i in self.encode(l)], device="cuda")
        assert len(self.letters) == len(LETTERS)

    def ask(self, session, item, question, blind=False):
        """`session` is left as it was, except that `blind` clears it."""
        letters, right, logits = "", 0, []
        for options, answer, order in rotations(item):
            if blind:
                session.state = LanguageState(self.engine)
                text = self.engine.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": question + options}]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([self.encode(text)], device="cuda")
            else:
                ids = session.question_ids(question + options)
            saved = session.state.save() if session.state.length else None
            self.engine._pick(session.extend_text(ids))
            got = self.letter_logits(len(order))
            if saved:
                session.state.restore(saved)
            choice = got.index(max(got))
            letters += LETTERS[choice]
            right += choice == answer
            logits.append(got)
        return dict(score=right / len(letters), letters=letters, logits=logits)

    def letter_logits(self, count):
        """For the token the engine last picked."""
        return self.engine.logits[0, self.letters[:count]].float().tolist()


def answer(scorer, session, q):
    got = scorer.ask(session, q, prompt(q, session.latest_stamp))
    return dict(id=q["id"], tokens=session.state.length, score=got["score"], letters=got["letters"])


# ---- reading results

def score(letters):
    return mean(LETTERS.index(l) == -i % len(letters) for i, l in enumerate(letters))


class Scores:
    """Rows of a results table, one per question, or the part of them that `where` selects."""

    def __init__(self, rows):
        self.rows = rows

    def where(self, keep):
        return Scores([r for r in self.rows if keep(r)])

    def of(self, arm):
        """Score per question. An arm ending in * is the mean of its three seeds."""
        arms = [arm[:-1] + s for s in ("", "-s1", "-s2")] if arm.endswith("*") else [arm]
        if any(not r[a] for r in self.rows for a in arms):
            raise ValueError(f"{arm}: not run on every question")
        return [mean(score(r[a]) for a in arms) for r in self.rows]

    def mean(self, arm):
        return f"{100 * mean(self.of(arm)):.2f}%"

    def change(self, arm, base="keep220"):
        got = interval([(r.get("source", "") + r["video"], a - b) for r, a, b in zip(self.rows, self.of(arm), self.of(base))])
        return "{:+.2f} ({:+.2f} to {:+.2f})".format(*got)
