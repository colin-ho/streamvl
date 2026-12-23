import unittest
from scripts.omit_report import aggregate, MODES


class Report(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for i in range(8):
            for mode in MODES:
                n = 220 if mode in ("fresh", "reuse") else 110
                self.rows.append(dict(video=i, mode=mode, visual=n, groups=1, seconds=n,
                                      prefill=n/2, kv=n*100, peak=1000,
                                      answers=[dict(id=i, kind="current", score=.5, length=n+7, position=30)]))

    def test_paired(self):
        result = aggregate(self.rows)
        self.assertEqual(result["seconds_interval"], [2,2])
        self.assertEqual(result["omit_minus_fresh"], [0,0])

    def test_bad_coverage(self):
        for rows in [self.rows[:-1], self.rows+self.rows[:1]]:
            with self.assertRaises(ValueError):
                aggregate(rows)

    def test_positions(self):
        self.rows[-1]["answers"][0]["position"] -= 1
        with self.assertRaises(ValueError):
            aggregate(self.rows)
