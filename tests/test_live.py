"""Scheduling, checked with a fake model. Needs no GPU."""
import time

import pytest

from streamvl.live import replay


class FakeSession:
    fps = 20  # a pair every 0.1 s, ready 0.05 s in

    def __init__(self, cost=.01):
        self.cost, self.seen, self.newest, self.answering = cost, [], -1, False

    def add_pair(self, index, frames):
        assert not self.answering, "added a pair without pausing the answer"
        time.sleep(self.cost)
        self.seen.append(index)
        self.newest = index


class FakeAnswer:
    def __init__(self, session, question, count):
        self.session, self.left, self.done, self.text = session, count, False, question
        session.answering = True

    def step(self):
        assert self.session.answering
        time.sleep(.01)
        self.left -= 1
        if not self.left:
            self.done, self.session.answering = True, False

    def pause(self):
        self.session.answering = False

    def resume(self):
        self.session.answering = True


def play(policy, questions, pairs=12, cost=.01, **kwargs):
    session = FakeSession(cost)
    log = replay(session, ((i, None) for i in range(pairs)), questions, policy,
                 answer=FakeAnswer, **kwargs)
    return session, log


def worst_wait(log):
    return max(started - available for available, started, _ in log.pairs)


@pytest.mark.parametrize("policy", ["finish", "interleave"])
def test_every_pair_once_and_never_early(policy):
    session, log = play(policy, [(.22, "a", 5), (.61, "b", 5)])
    assert session.seen == list(range(12)) and not log.dropped
    assert all(started >= available for available, started, _ in log.pairs)
    assert [q["text"] for q in log.questions] == ["a", "b"]
    for q in log.questions:
        assert q["started"] >= q["arrival"]
        # Sees every pair released before it arrived, and none released after.
        assert q["newest_pair"] == int((q["arrival"] - .05) / .1)


def test_interleaving_bounds_the_wait():
    question = [(.22, "long", 40)]  # about 0.4 s of answering
    _, finish = play("finish", question)
    _, interleave = play("interleave", question)
    assert worst_wait(finish) > .25 and finish.max_queue >= 3
    assert worst_wait(interleave) < .08 and interleave.questions[0]["pauses"] >= 3


def test_overload_drops_oldest_and_reports_it():
    session, log = play("finish", [], pairs=15, cost=.3, queue_limit=2)
    assert log.dropped and log.max_queue == 2
    assert sorted(session.seen + log.dropped) == list(range(15))
    assert session.seen[-1] == 14


def test_source_errors_surface():
    def broken():
        yield 0, None
        raise OSError("camera unplugged")
    with pytest.raises(OSError, match="unplugged"):
        replay(FakeSession(), broken(), [], answer=FakeAnswer)
