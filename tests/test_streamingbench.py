import unittest

from scripts.sampling_report import layout
from scripts.streamingbench import RATES, interval, pairs, seconds


class TestSampling(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(seconds('08:01'), seconds('00:08:01'))
        self.assertEqual(seconds('00:00:12'), 12)

    def test_boundaries(self):
        self.assertEqual(pairs(4, .25), 0)
        self.assertEqual(pairs(5, .25), 1)
        self.assertEqual(pairs(12, .25), 1)
        self.assertEqual(pairs(13, .25), 2)
        self.assertEqual(pairs(10, 2), 10)

    def test_no_future_or_missing_complete_pair(self):
        for rate in RATES:
            for time in range(5, 241):
                count = pairs(time, rate)
                self.assertGreater(count, 0)
                self.assertLess((2 * count - 1) / rate, time)
                self.assertGreaterEqual((2 * count + 1) / rate, time)

    def test_slower_rates_are_subsets_of_the_fastest_grid(self):
        for rate in RATES:
            stride = int(max(RATES) / rate)
            self.assertEqual(stride * rate, max(RATES))
            self.assertEqual(5 / rate, 5 * stride / max(RATES))

    def test_interval_resamples_videos_not_questions(self):
        low, high = interval({1: [1] * 50, 2: [0] * 50})
        self.assertEqual((low, high), (0, 1))

    def test_report_layout_matches_what_the_model_got(self):
        self.assertEqual(layout(19, .5), ([(0, 2), (4, 6), (8, 10), (12, 14), (16, 18)], None))
        shown, dropped = layout(198, .5)
        self.assertEqual((shown[-1], dropped), ((192, 194), 196))
        for rate in (2, 4, 8):
            self.assertTrue(all(layout(t, rate)[1] is None for t in range(5, 241)))
