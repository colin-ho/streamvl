"""Multiple-choice accuracy by how much history the model sees.

A question at time T sees only [T - window, T). Each is asked once per
option, with the options rotated, so a preference for one letter cannot help, and scored by
the most likely letter. "none" shows no video, to expose guessable questions.
Runs unpaced: this measures answers, not speed.
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from streamvl.engine import REVISION, Engine
from streamvl.memory import LanguageState, MemorySession
from streamvl.video import stream_pairs

LETTERS = "ABCDE"
SHORT = " Answer in one short sentence."
# Ways to ask about the present. {t} is the stamp of the newest frame pair.
NOW = {"plain": "What is the person doing right now?",
       "latest": "What is the person doing in the latest frames?",
       "clock": "It is now <{t:.1f} seconds>. What is the person doing right now?",
       "clock + latest": "The latest frames are at <{t:.1f} seconds>. "
                         "What is the person doing in those latest frames?"}


def rotations(item):
    """Yield (prompt options text, index of the correct letter)."""
    options = [item["answer"], *item["wrong"]]
    for shift in range(len(options)):
        order = options[shift:] + options[:shift]
        lines = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, order))
        yield f"\n{lines}\nAnswer with the letter only.", order.index(item["answer"]), order


def phrasings(item):
    stamp = item["time"] - 1 + .25  # mean time of the last pair's two frames, at 2 fps
    if item["kind"] == "past":
        return [("plain", item["question"]),
                ("clock", f"It is now <{stamp:.1f} seconds>. {item['question']}")]
    return [(name, text.format(t=stamp)) for name, text in NOW.items()]


class Scorer:
    def __init__(self, engine):
        self.engine = engine
        encode = lambda t: engine.processor.tokenizer(t, add_special_tokens=False)["input_ids"]
        ids = [encode(l) for l in LETTERS]
        assert all(len(i) == 1 for i in ids)
        self.letters, self.encode = torch.tensor([i[0] for i in ids], device="cuda"), encode

    def _logits(self, session, ids, count):
        saved = session.state.save() if session.state.length else None
        hidden = session.extend_text(ids)[:, -1]
        logits = self.engine.model.lm_head(hidden)[0, self.letters[:count]].float().tolist()
        if saved:
            session.state.restore(saved)
        return logits

    def ask(self, session, item, question, blind=False):
        """The option chosen in each rotation, and the share that were correct."""
        chosen, right, all_logits = [], 0, []
        for options, answer, order in rotations(item):
            if blind:
                session.state = LanguageState(self.engine)
                text = self.engine.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": question + options}]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([self.encode(text)], device="cuda")
            else:
                ids = session.question_ids(question + options)
            logits = self._logits(session, ids, len(order))
            all_logits.append(logits)
            choice = logits.index(max(logits))
            chosen.append(order[choice])
            right += choice == answer
        return {"score": right / len(chosen), "chosen": chosen, "letter_logits": all_logits}


def interval(scores_by_group, draws=4000):
    """95% bootstrap interval of the mean, resampling distinct questions."""
    rng, groups = random.Random(0), list(scores_by_group.values())
    means = sorted(statistics.mean(s for g in rng.choices(groups, k=len(groups)) for s in g)
                   for _ in range(draws))
    return means[int(.025 * draws)], means[int(.975 * draws)]


def report(rows, windows):
    def line(label, subset):
        cells = []
        for window in windows:
            picked = [r for r in subset if r["window"] == window]
            if not picked:
                cells.append(f"{'-':>21}")
                continue
            groups = {}
            for r in picked:  # repeats of one past question are not independent
                key = r["time"] if r["kind"] == "now" else r["question"]
                groups.setdefault(key, []).append(r["score"])
            low, high = interval(groups)
            mean = statistics.mean(r["score"] for r in picked)
            cells.append(f"{mean:.0%} ({low:.0%}-{high:.0%}) {len(picked):>2}".rjust(21))
        print(f"{label:<22}" + "".join(cells))

    print("mean score, 95% interval, questions asked")
    print(f"{'':<22}" + "".join(
        f"{w if isinstance(w, str) else f'last {w} s':>21}" for w in windows))
    now = [r for r in rows if r["kind"] == "now"]
    for name in NOW:
        line(f"now, {name}", [r for r in now if r["phrasing"] == name])
    past = [r for r in rows if r["kind"] == "past"]
    for name in ("plain", "clock"):
        subset = [r for r in past if r["phrasing"] == name]
        line(f"past, {name}", subset)
        line("  answer in view", [r for r in subset if r["in_view"]])
        line("  answer out of view", [r for r in subset if not r["in_view"]])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--questions", type=Path, default=ROOT / "evals" / "kitchen.json")
    parser.add_argument("--windows", type=int, nargs="*", default=[10, 60],
                        help="recent windows in seconds; full history is always included")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    items = json.loads(args.questions.read_text())["questions"]
    times = sorted({q["time"] for q in items})
    engine = Engine()
    scorer, blind = Scorer(engine), MemorySession(engine)
    session = MemorySession(engine, max_pairs=max([1, *args.windows]))  # one pair per second
    windows, rows, free = ["none", *args.windows, "all"], [], []

    def evaluate(window, now):
        start = now if window == "none" else 0 if window == "all" else now - window
        for item in (q for q in items if q["time"] == now):
            for name, question in phrasings(item):
                rows.append({"kind": item["kind"], "time": now, "question": item["question"],
                             "answer": item["answer"], "window": window, "phrasing": name,
                             "in_view": item["evidence"][0] >= start,
                             **scorer.ask(blind if window == "none" else session, item, question,
                                          blind=window == "none")})
                if item["kind"] == "now" and window != "none" and name in ("plain", "clock"):
                    free.append({"time": now, "window": window, "phrasing": name,
                                 "answer": item["answer"],
                                 "said": session.ask_memory(question + SHORT, 32, clock=False).text})

    for index, frames in stream_pairs(args.video, end=times[-1]):
        session.add_pair(index, frames)
        now = index + 1
        if now not in times:
            continue
        evaluate("none", now)
        evaluate("all", now)
        everything = session.state
        for window in args.windows:
            if window >= now:  # the window already covers everything
                for log in (rows, free):
                    log.extend([{**r, "window": window} for r in log
                                if r["time"] == now and r["window"] == "all"])
                continue
            session.restart(now - window)
            evaluate(window, now)
        session.state, session.memory_start = everything, 0
        torch.cuda.empty_cache()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    path = args.out / f"accuracy-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"commit": commit, "revision": REVISION,
                                "args": {k: str(v) for k, v in vars(args).items()},
                                "rows": rows, "free_form": free}, indent=1))
    report(rows, windows)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
