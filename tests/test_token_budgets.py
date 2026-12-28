from copy import deepcopy

import pytest

from scripts.token_budgets import verify

QUESTIONS = [dict(video="a", id="one", pair_count=2, history_tokens=460, options=2)]


def recorded():
    def run(n):
        return dict(counts=[220, n], calls=[[2, 220 + n, 240 + n]],
                    answers=[["one", 2, 240 + n, 55, 1, [0, 1]]])
    return dict(video="a", runs={"keep220": run(220), "cosine": run(21), "random": run(21)})


def test_a_good_record_passes():
    verify(recorded(), QUESTIONS)


@pytest.mark.parametrize("key,value", [
    ("counts", [220, 60]), ("answers", []), ("calls", [[1, 241, 261]]),
    ("answers", [["one", 2, 260, 55, 1, [0, 1]]]), ("answers", [["one", 2, 261, 55, 1, [1, 1]]])])
def test_a_corrupt_record_fails(key, value):
    row = deepcopy(recorded())
    row["runs"]["random"][key] = value
    with pytest.raises(ValueError):
        verify(row, QUESTIONS)
