"""CPU checks for what the experiments share."""
import pytest

from scripts.common import TARGET, VISUAL, batches, interval, kept, needed, replay_stats, sampled_frames
from scripts.streamingbench import pairs
from streamvl.video import latest_samples


def test_batches_end_at_the_target_or_the_question():
    assert list(batches(0, [220, 0, 220], 880)) == [range(3)]
    assert list(batches(3, [], 880)) == []
    assert list(batches(3, [0, 0], 880)) == [range(3, 5)]
    assert list(batches(5, [200] * 6, 880)) == [range(5, 10), range(10, 11)]


def test_batches_cover_every_pair_in_order():
    counts = [0, 22, 40, 220, 0, 220, 77, 0, 11] * 20
    for target in (880, TARGET):
        got = list(batches(0, counts, target))
        assert [n for c in got for n in c] == list(range(len(counts)))
        for c in got[:-1]:
            assert sum(counts[c.start:c.stop - 1]) < target <= sum(counts[c.start:c.stop])


def test_batches_reject_bad_input():
    for start, counts, target in ((0, [220], 0), (-1, [220], 880), (0, [-1], 880)):
        with pytest.raises(ValueError):
            list(batches(start, counts, target))


def test_kept_tokens_are_exact_nested_and_whole_for_the_first_pair():
    assert kept(0, 124) == list(range(VISUAL)) == kept(7, VISUAL)
    for i in range(1, 200):
        small, large = kept(i, 124), kept(i, 165)
        assert len(set(small)) == 124 and len(set(large)) == 165
        assert set(small) < set(large) and small == sorted(small)
        assert small == kept(i, 124)
    assert kept(1, 124) != kept(2, 124)


def test_sampled_frames_come_before_the_question():
    for tenths in range(50, 700):
        at = tenths / 10
        for fps in (1, .5):
            n = pairs(at, fps)
            last = sampled_frames(n - 1, fps)[1]
            remembered = (2 * (n - 1) + 1) / fps
            assert n > 0 and last / 2 < at and last < needed(at) and last / 2 == remembered
            late = [i / 2 for i in latest_samples(at, 2)]
            assert late[1] <= remembered or late[0] >= remembered
        assert 2 * pairs(at, 2) <= needed(at) + 1


def test_one_fps_uses_whole_seconds():
    assert sampled_frames(0, 1) == [0, 2]
    assert sampled_frames(3, 1) == [12, 14]
    assert sampled_frames(1, .5) == [8, 12]


def test_interval_brackets_the_mean():
    mean, low, high = interval([(i, i % 2) for i in range(40)], draws=2000)
    assert 0 < low < mean == 50 < high < 100


def test_replay_stats():
    got = replay_stats(dict(pairs=[(.5, .5, .6), (1.5, 1.7, 1.8)],
                            questions=[dict(arrival=1., tokens=[1.1, 1.2, 1.5])]))
    assert [round(x) for x in got["pair_delay_ms"]] == [100, 300]
    assert [round(x) for x in got["ttft_ms"]] == [100]
    assert [round(x) for x in got["token_gap_ms"]] == [100, 300]
    assert 1 < got["lag_s"]["max"] < 1.4
