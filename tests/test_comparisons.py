import unittest
from scripts.comparisons import PAIRS, choices, runs, spread


class Comparisons(unittest.TestCase):
    def test_every_choice_ends_at_the_question_with_the_same_number_of_pairs(self):
        for stop in list(range(1, 200)) + [1500, 1920, 2700]:
            for name, pairs in choices(stop).items():
                self.assertEqual(pairs, sorted(set(pairs)), (name, stop))
                self.assertEqual(len(pairs), min(stop, PAIRS), (name, stop))
                self.assertEqual(pairs[-1], stop - 1)
                self.assertGreaterEqual(pairs[0], 0)

    def test_spread_reaches_both_ends_evenly(self):
        got = spread(60, 1889)
        gaps = {b - a for a, b in zip(got, got[1:])}
        self.assertEqual((got[0], got[-1], gaps), (0, 1888, {32}))

    def test_mix_is_the_latest_half_minute_plus_a_spread(self):
        got = choices(2000)["mix"]
        self.assertEqual(got[30:], list(range(1970, 2000)))
        self.assertEqual((got[0], got[29]), (0, 1969))

    def test_runs_cover_every_pair_once(self):
        wanted = {0, 1, 4, 30, 31, 100}
        self.assertEqual(runs(wanted), [[0, 5], [30, 32], [100, 101]])


if __name__ == "__main__":
    unittest.main()
