"""How the experiments pick, prompt and score questions, and the numbers in the post. Needs no GPU."""
import csv
import json
from statistics import median

import pytest

from experiments import data, latency, live, lvbench
from experiments.common import (RESULTS, TARGET, VISUAL, Scores, batches, interval, kept, needed, pairs, rotations,
                                score, split)
from streamvl.video import latest_samples


# ---- shared rules

def test_batches_cover_every_pair_in_order():
    assert list(batches([220, 0, 220], 880)) == [range(3)] and list(batches([], 880)) == []
    counts = [0, 22, 40, 220, 0, 220, 77, 0, 11] * 20
    for target in (880, TARGET):
        got = list(batches(counts, target))
        assert [n for c in got for n in c] == list(range(len(counts)))
        for c in got[:-1]:
            assert sum(counts[c.start:c.stop - 1]) < target <= sum(counts[c.start:c.stop])


def test_kept_tokens_are_exact_nested_and_whole_for_the_first_pair():
    assert kept(0, 124) == list(range(VISUAL)) == kept(7, VISUAL)
    for i in range(1, 200):
        small, large = kept(i, 124), kept(i, 165)
        assert len(set(small)) == 124 and len(set(large)) == 165
        assert set(small) < set(large) and small == sorted(small) == kept(i, 124)
    assert kept(1, 124) != kept(2, 124)


def test_no_sampled_frame_is_later_than_the_question():
    for tenths in range(50, 700):
        at = tenths / 10
        for fps in (.25, .5, 1, 2, 4, 8):
            newest = (2 * pairs(at, fps) - 1) / fps
            assert newest < at <= newest + 2 / fps
        assert max(latest_samples(at, 2)) == needed(at) - 1 < 2 * at
        for fps in (1, .5):  # the newest pair follows on from what was sampled, or is not needed
            remembered = (2 * pairs(at, fps) - 1) / fps
            first, last = (i / 2 for i in latest_samples(at, 2))
            assert remembered <= first or remembered >= last


def test_split_covers_each_video_once_and_evenly():
    groups = {str(i): [i] for i in range(1, 30)}
    parts = split(groups, lambda q: q[0], 4)
    assert sorted(v for p in parts for v in p) == sorted(groups)
    sums = [sum(map(int, p)) for p in parts]
    assert max(sums) - min(sums) < 10


def test_interval_resamples_videos_not_questions():
    mean, low, high = interval([(i, i % 2) for i in range(40)], draws=2000)
    assert 0 < low < mean == 50 < high < 100
    assert interval([(1, 1)] * 50 + [(2, 0)] * 50, draws=2000) == [50, 0, 100]


def test_rotations_put_the_answer_at_every_letter():
    item = dict(answer="a pan", wrong=["a cup", "a knife", "a towel"])
    right = []
    for text, answer, order in rotations(item):
        assert order[answer] == item["answer"] and f"{'ABCD'[answer]}. a pan" in text
        right.append("ABCD"[answer])
    assert sorted(right) == list("ABCD") and score("".join(right)) == 1
    assert score("AAAA") == .25


# ---- question selection

@pytest.mark.skipif(not all((data.DATA / f).exists() for f in ("ovo/ovo_bench_new.json", "sb/questions.csv")),
                    reason="annotations not downloaded")
def test_benchmark_questions_are_well_formed():
    for source, count in (("sb101", 198), ("ovo", 953)):
        items = data.questions(source)
        assert len({q["id"] for q in items}) == len(items) == count
        for q in items:
            assert 5 <= q["time"] <= 1080 and q["answer"] not in q["wrong"] and 1 <= len(q["wrong"]) <= 4
    sizes = json.loads(data.OVO_VIDEOS.read_text())
    assert not any(data.ovo_held_out(q["video"]) for q in data.questions("ovo")) and sizes


Q = "What is it?\n(A) one\n(B) two\n(C) three\n(D) four"


def asked(reference, minutes=60, length=None, question=Q):
    qa = dict(uid="1", question=question, answer="B", question_type=["x"], time_reference=reference)
    video = dict(key="abcdefghijk", type="tv", video_info=dict(duration_minutes=minutes), qa=[qa])
    rows = lvbench.select([video], {"abcdefghijk": length or minutes * 60}, lvbench.Counter())
    return [(r["column"], r["time"]) for r in rows]


def test_lvbench_annotations():
    assert lvbench.evidence("04:45-05:49") == (285, 349)
    assert lvbench.evidence("1:00:00-1:00:05") == (3600, 3605)
    assert lvbench.evidence("None") is None and lvbench.evidence("05:00-04:00") is None
    assert lvbench.parse(dict(question=Q, answer="B", uid="1")) == ("What is it?", "two", ["one", "three", "four"])


def test_lvbench_asks_after_the_evidence_and_25_minutes_later():
    assert asked("04:45-05:49") == [("now", 350), ("later", 1850)]
    assert asked("38:14-38:14") == [("recent", 2295)]
    for reference in ("03:00-05:01", "06:50-07:01", "24:00-24:59", "44:30-45:01", "30:00-31:01"):
        assert asked(reference) == [], reference
    assert asked("06:00-06:30", minutes=31) == []
    assert asked("04:00-04:10", question=Q.replace("it?", "it at 04:05?")) == []  # names the time
    assert asked("04:00-04:10", length=3000) == []  # another cut of the video


def test_60_pairs_always_end_at_the_question():
    for stop in [*range(1, 200), 1500, 1920, 2700]:
        for name, chosen in lvbench.choices(stop).items():
            assert chosen == sorted(set(chosen)) and len(chosen) == min(stop, 60), (name, stop)
            assert chosen[0] >= 0 and chosen[-1] == stop - 1
    assert lvbench.spread(60, 1889) == list(range(0, 1889, 32))
    mix = lvbench.choices(2000)["mix"]
    assert mix[30:] == list(range(1970, 2000)) and (mix[0], mix[29]) == (0, 1969)


# ---- the post's numbers

def table(name, keep=lambda r: True):
    with (RESULTS / name).open(newline="") as f:
        return Scores([r for r in csv.DictReader(f) if keep(r)])


def test_accuracy():
    rows = table("accuracy.csv", lambda r: r["source"] != "sb201" and not r["id"].startswith("heldout "))
    assert len(rows.rows) == 1151
    assert [rows.mean(a) for a in ("keep220", "keep165", "keep124*", "no-video")] == ["77.35%", "76.25%", "75.87%", "41.40%"]
    assert rows.change("keep124*") == "-1.48 (-2.18 to -0.81)"


def test_lvbench():
    for column, want in (("now", ["77.23%", "76.96%", "77.41%"]), ("later", ["69.02%", "69.29%", "39.46%"]),
                         ("recent", ["66.32%", "66.97%", "71.50%"])):
        rows = table("lvbench.csv", lambda r: r["column"] == column)
        assert [rows.mean(a) for a in ("all", "drop44", "minute")] == want


def test_latency():
    got = json.loads((RESULTS / "latency.json").read_text())
    minute = latency.by_length(got)[60]
    assert [[round(x) for x in minute[m]] for m in ("fla", "vision", "memory")] == [[673, 1026], [418, 772], [40, 390]]
    first = {}
    for r in got["stall"]:
        first.setdefault(r["kind"], median(r["new"]))
    assert first["cudnn"] > 380 and first["flash"] < .1


def test_live():
    got = json.loads((RESULTS / "live.json").read_text())
    waits = [live.delays(got[f"replay/64-{p}"]) for p in ("finish", "interleave")]
    assert [round(w["max_pair_delay"]) for w in waits] == [2201, 142]
    assert [round(w["max_token_gap"]) for w in waits] == [43, 130]
