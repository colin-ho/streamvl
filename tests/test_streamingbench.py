import unittest

from scripts.streamingbench import RATES, pairs, seconds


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
