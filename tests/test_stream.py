"""Reading video, and scheduling with a fake model. Needs no GPU."""
import time

import av
import numpy as np
import pytest

from experiments.live import ASK_EVERY, delays, events, measure, play, union
from streamvl.video import latest_samples, load_window, stream_pairs


@pytest.fixture(scope="module")
def numbered_video(tmp_path_factory):
    """Six seconds at 30 fps where frame n is a flat gray of brightness n."""
    path = tmp_path_factory.mktemp("video") / "numbered.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30, options={"crf": "0", "g": "50"})
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv444p"
        for n in range(180):
            image = np.full((64, 64, 3), n + 40, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize("start,end", [(0, 2), (3, 5), (4, 6)])
def test_samples_newest_visible_frame(numbered_video, start, end):
    frames, indices, _ = load_window(numbered_video, start, end)
    assert frames.shape == ((end - start) * 2, 3, 352, 640)
    assert indices == list(range(start * 2, end * 2))
    seen = frames.mean(axis=(1, 2, 3)) - 40
    expected = [i * 15 for i in indices]  # grid step of 0.5 s is 15 frames
    assert np.abs(seen - expected).max() < 3
    assert (seen < end * 30).all()


def test_rejects_split_pairs_and_missing_video(numbered_video):
    with pytest.raises(ValueError, match="pairs"):
        load_window(numbered_video, 0.5, 2.5)
    with pytest.raises(ValueError, match="ends before"):
        load_window(numbered_video, 4, 8)


def test_stream_matches_windows(numbered_video):
    pairs = dict(stream_pairs(numbered_video))
    assert list(pairs) == list(range(6))
    frames, _, _ = load_window(numbered_video, 2, 5)
    assert np.array_equal(np.concatenate([pairs[i] for i in (2, 3, 4)]), frames)


def test_latest_samples():
    assert latest_samples(7, 2) == (12, 13)  # 6.0 and 6.5 s
    assert latest_samples(6.01, 2) == (11, 12)  # 5.5 and 6.0 s
    with pytest.raises(ValueError):
        latest_samples(.5, 2)


# ---- one stream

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


def watch(policy, questions, pairs=12, cost=.01, **kwargs):
    session = FakeSession(cost)
    log = play(session, ((i, None) for i in range(pairs)), questions, policy,
                 answer=FakeAnswer, **kwargs)
    return session, log


def worst_wait(log):
    return max(started - available for available, started, _ in log["pairs"])


@pytest.mark.parametrize("policy", ["finish", "interleave"])
def test_every_pair_once_and_never_early(policy):
    session, log = watch(policy, [(.22, "a", 5), (.61, "b", 5)])
    assert session.seen == list(range(12)) and not log["dropped"]
    assert all(started >= available for available, started, _ in log["pairs"])
    assert [q["text"] for q in log["questions"]] == ["a", "b"]
    for q in log["questions"]:
        assert q["tokens"][0] >= q["arrival"]
        # Sees every pair released before it arrived, and none released after.
        assert q["newest_pair"] == int((q["arrival"] - .05) / .1)


def test_interleaving_bounds_the_wait():
    question = [(.22, "long", 40)]  # about 0.4 s of answering
    _, finish = watch("finish", question)
    _, interleave = watch("interleave", question)
    assert worst_wait(finish) > .25
    assert worst_wait(interleave) < .08


def test_overload_drops_oldest_and_reports_it():
    session, log = watch("finish", [], pairs=15, cost=.3, queue_limit=2)
    assert log["dropped"] and len(session.seen) + log["dropped"] == 15 and session.seen == sorted(session.seen)
    assert session.seen[-1] == 14


def test_source_errors_surface():
    def broken():
        yield 0, None
        raise OSError("camera unplugged")
    with pytest.raises(OSError, match="unplugged"):
        play(FakeSession(), broken(), [], "interleave", answer=FakeAnswer)


def test_delays():
    got = delays(dict(pairs=[(.5, .5, .6), (1.5, 1.7, 1.8)], questions=[dict(arrival=1., tokens=[1.1, 1.2, 1.5])]))
    assert [round(got[k]) for k in ("ttft", "max_pair_delay", "max_token_gap")] == [100, 300, 300]
    assert .9 < got["max_age_s"] < 1.4


# ---- several streams

def test_events_are_ordered_and_complete():
    got = events(4, 60, True)
    assert [e[0] for e in got] == sorted(e[0] for e in got)
    for i in range(4):
        assert [k for _, s, k in got if s == i and k is not None] == list(range(60))
        asked = [t for t, s, k in got if s == i and k is None]
        assert len(asked) >= 60 // ASK_EVERY - 1 and asked[0] > 1 + i / 4  # never before its first pair
    assert all(k is not None for _, _, k in events(4, 60, False))


def test_falling_behind_is_detected():
    def run(work, n):
        now, done = 0, []
        for at, _, k in events(n, 60, False):
            begin = max(now, at)
            now = begin + work
            done.append((at, k, begin, now, None))
        return measure(60, done)
    assert run(.07, 12)["keeps_up"] and not run(.07, 16)["keeps_up"]
    assert run(.07, 1)["late_max_ms"] == pytest.approx(70)


def test_union_counts_overlap_once():
    assert union([(0, 2), (1, 3), (5, 6)]) == 4
