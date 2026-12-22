"""Checks the answer key and scoring helpers. Needs no GPU or video."""
import json
from collections import Counter
from pathlib import Path

from scripts.accuracy import interval, phrasings, rotations

ITEMS = json.loads((Path(__file__).parent.parent / "evals" / "kitchen.json").read_text())["questions"]


def test_key_is_answerable():
    for item in ITEMS:
        start, end = item["evidence"]
        assert 0 <= start < end <= item["time"], item  # evidence was already seen
        assert len({item["answer"], *item["wrong"]}) == 4, item
    keys = Counter((i["question"], i["time"]) for i in ITEMS)
    assert max(keys.values()) == 1


def test_rotations_put_the_answer_at_every_letter():
    for item in ITEMS:
        seen = []
        for text, answer, order in rotations(item):
            assert order[answer] == item["answer"]
            assert f"{'ABCD'[answer]}. {item['answer']}" in text
            seen.append(answer)
        assert sorted(seen) == [0, 1, 2, 3]


def test_stated_time_matches_the_prompt_stamp():
    from streamvl.video import PAIR
    item = next(i for i in ITEMS if i["kind"] == "now")
    pair = item["time"] - 1  # newest pair at 2 frames/s
    stamp = (pair * PAIR + (pair * PAIR + 1)) / 2 / 2
    assert f"<{stamp:.1f} seconds>" in dict(phrasings(item))["clock"]


def test_interval_brackets_the_mean():
    low, high = interval({i: [i % 2] for i in range(20)})
    assert 0 < low < .5 < high < 1
    assert interval({0: [1.], 1: [1.]}) == (1, 1)
