import unittest
from scripts.limits import ASK_EVERY, events, measure, split


class Limits(unittest.TestCase):
    def test_split_covers_each_video_once(self):
        groups = {str(i): [i] for i in range(1, 30)}
        parts = split(groups, lambda q: q[0], 4)
        self.assertEqual(sorted(v for p in parts for v in p), sorted(groups))
        sums = [sum(map(int, p)) for p in parts]
        self.assertLess(max(sums) - min(sums), 10)

    def test_events_are_ordered_and_complete(self):
        got = events(4, 60, True)
        self.assertEqual([e[0] for e in got], sorted(e[0] for e in got))
        for i in range(4):
            self.assertEqual([k for _, s, k in got if s == i and k is not None], list(range(60)))
            self.assertGreaterEqual(sum(s == i and k is None for _, s, k in got), 60 // ASK_EVERY - 1)
            first = next(t for t, s, k in got if s == i and k is None)
            self.assertGreater(first, 1 + i / 4)  # never asked before its first pair
        self.assertFalse([e for e in events(4, 60, False) if e[2] is None])

    def test_falling_behind_is_detected(self):
        def play(work, n):
            now, done = 0, []
            for at, i, k in events(n, 60, False):
                begin = max(now, at)
                now = begin + work
                done.append((at, i, k, begin, now, None, 0))
            return measure(n, 60, done)
        self.assertTrue(play(.07, 12)["keeps_up"])
        self.assertFalse(play(.07, 16)["keeps_up"])
        self.assertAlmostEqual(play(.07, 1)["delay_max"], 70, places=1)


if __name__ == "__main__":
    unittest.main()
