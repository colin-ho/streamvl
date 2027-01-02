"""How streams.py schedules streams, finds the most that fit, and the post's numbers. Needs no GPU."""
import json
from types import SimpleNamespace

import pytest
import torch

from experiments import streams, streams_accuracy
from experiments.common import RESULTS
from experiments.streams import FEWEST, GROUP, PARTS_OF, STEPS, TOGETHER, Streams, covered, most
from streamvl.engine import GrowingLayer


# ---- shared rules

@pytest.mark.parametrize("step", ["baseline", "group", "batch"])
def test_every_second_once_and_questions_see_it(step):
    """Nobody waits here, so this is the order of work and not its timing."""
    fake, seen, passes = Streams.__new__(Streams), {}, []
    fake.on, fake.engine = PARTS_OF[step], SimpleNamespace(stop_ids={7})

    def add_video(pairs, one_pass=False):
        passes.append((pairs, one_pass))
        for i, k in pairs:
            assert k == seen.get(i, -1) + 1
            seen[i] = k

    def ask(i):
        assert fake.engine.stop_ids == set()
        asked.append((i, seen[i]))
        return SimpleNamespace(ttft_ms=0, token_ids=[1])
    asked, fake.add_video, fake.ask = [], add_video, ask
    n, seconds = 12, 30
    done, answers, stopped = fake.play(n, seconds, paced=False)
    assert stopped is None and seen == {i: seconds - 1 for i in range(n)} and fake.engine.stop_ids == {7}
    assert len(answers) == len(asked) == sum(d[2] is None for d in done) > n
    for (i, last), (_, at, _) in zip(asked, answers):
        arrived = int(at - i / n) - 1  # the last second of video that was there when the question came
        assert last >= arrived or step != "group" and last == arrived - 1  # unless it was still waiting in line
    shared = [pairs for pairs, one_pass in passes if one_pass]
    if step == "batch":
        assert shared and all(FEWEST <= len(pairs) == len({i for i, _ in pairs}) <= TOGETHER for pairs in shared)
    else:
        assert not shared and max(len(pairs) for pairs, _ in passes) == (GROUP if step == "group" else 1)


def test_a_backlog_never_puts_a_stream_in_a_pass_twice(monkeypatch):
    """On a clock that only work and waiting move. The fifth piece of video takes 2.5 s, so several seconds of every stream wait."""
    fake, clock, passes = Streams.__new__(Streams), [0.0], []
    wait = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    monkeypatch.setattr(streams, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=wait))
    fake.on, fake.engine = PARTS_OF["batch"], SimpleNamespace(stop_ids=set())

    def add_video(pairs, one_pass=False):
        passes.append([i for i, _ in pairs])
        wait(2.5 if len(passes) == 5 else .05)
    fake.add_video, fake.ask = add_video, lambda i: SimpleNamespace(ttft_ms=0, token_ids=[1])
    done, _, stopped = fake.play(4, 20)
    assert stopped is None and max(end - at for _, at, k, _, end, _ in done if k is not None) > 2
    assert max(map(len, passes)) == 4 and all(len(set(p)) == len(p) for p in passes)
    passes.clear()
    fake.add_video = lambda pairs, one_pass=False: wait(.5)
    fake.on = PARTS_OF["baseline"]
    assert fake.play(4, 20)[2] == "late"


@pytest.mark.parametrize("fits", [0, 1, 9, 56])
@pytest.mark.parametrize("start", [1, 9, 40])
def test_finds_the_most_streams_from_any_start(fits, start):
    fake = SimpleNamespace(try_=lambda n: (dict(keeps_up=n <= fits, stopped=None, ttft_p50=50), []))
    best, tried = most(fake, start, dict(ttft_p50=60))
    assert best == fits
    assert all(len(tried[n]) == 2 for n in tried)
    assert most(fake, start, dict(ttft_p50=40))[0] == 0  # too slow to answer, however few


def test_most_needs_two_passes_of_three():
    results = iter([True, False, True, False, True, False])
    fake = SimpleNamespace(try_=lambda n: (dict(keeps_up=next(results), stopped=None), []))
    best, tried = most(fake, 5, {})
    assert best == 5 and [t["ok"] for t in tried[5]] == [True, False, True] and [t["ok"] for t in tried[6]] == [False, True, False]


def test_covered_counts_a_shared_pass_once():
    assert covered([(0, 2), (0, 2), (1, 3), (5, 6), (5.5, 5.7)]) == 4


def test_resizing_gives_back_the_room_of_a_shorter_stream():
    layer, (keys, values) = GrowingLayer(max_length=2**18), torch.randn(2, 1, 1, 5000, 2)
    layer.update(keys[..., :3000, :], values[..., :3000, :])
    assert layer.capacity == streams.buffer_length(3000) == 4096
    layer.update(keys[..., 3000:, :], values[..., 3000:, :])
    assert layer.capacity == streams.buffer_length(5000) == 8192
    shorter = streams.resized(layer, 3000)
    assert shorter.capacity == 4096 and torch.equal(shorter.keys, keys[..., :3000, :]) and torch.equal(shorter.values, values[..., :3000, :])


# ---- the post's numbers

def lines(capsys, report, *args):
    report(*args)
    return capsys.readouterr().out.splitlines()


def test_most_streams(capsys):
    got = lines(capsys, streams.report, json.loads((RESULTS / "streams.json").read_text()))
    rows = [[c.strip() for c in line.split("|")] for line in got if line.count("|") == 7 and not line.startswith("step")]
    assert [int(r[1]) for r in rows] == [9, 18, 9, 10, 19, 26, 31, 33, 36, 40] + [8, 14, 7, 9, 20, 26, 27, 28, 31, 36]
    first, last = rows[0], rows[9]
    assert (first[4].split(" / ")[0], first[5].split(" / ")[0]) == ("76", "495")
    assert (last[4].split(" / ")[0], last[5].split(" / ")[0]) == ("29", "176")
    assert "    out of every second: 691 ms of video and 256 ms of questions, 47 GB in use" in got


def test_accuracy(capsys):
    got = lines(capsys, streams_accuracy.report)
    scores = [line.split(": ")[1].split("%")[0] for line in got if line.startswith("  ")]
    assert scores[:6] == ["75.75", "75.78", "75.89", "75.69", "75.97", "75.82"]  # short videos
    assert any("8-bit" in line and "-0.20 (-0.57 to +0.15) against flash3" in line for line in got)


def test_steps_add_up():
    assert [len(PARTS_OF[s]) for s in STEPS] == list(range(1, len(STEPS) + 1)) and PARTS_OF["baseline"] == ()
