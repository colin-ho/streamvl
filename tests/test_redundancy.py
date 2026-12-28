import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.redundancy import compare, packed, study, summarize, words


class TestRedundancy(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(7).integers(-100, 101, (220, 2560)).astype("f4")

    def test_roundtrip(self):
        x, y = words(self.x), words(-self.x)
        raw = zlib.decompress(packed(x ^ y))
        delta = np.frombuffer(raw, "u1").reshape(2, -1).T.copy().view("<u2").reshape(x.shape)
        np.testing.assert_array_equal(x ^ delta, y)
        with self.assertRaises(ValueError):
            words(np.array([.1], dtype="f4"))

    def test_scale_and_position(self):
        y = self.x * 2
        stats, grid = compare(self.x, y)
        self.assertAlmostEqual(stats["relative_l2"], .5, places=5)
        self.assertEqual(stats["fraction_ge_099"], 1)
        y[23] *= -1
        _, grid = compare(self.x, y)
        self.assertAlmostEqual(grid[1, 3], -1, places=5)
        self.assertEqual((grid < .99).sum(), 1)

    def test_repeat_and_reset(self):
        frames = np.zeros((2, 3, 352, 640), "u1")
        with TemporaryDirectory() as d:
            rows = []
            for name, x in [("a", self.x), ("b", -self.x)]:
                pairs = [(3, frames, x), (4, frames, x)]
                rows.extend(study(pairs, name, "unknown", 3, 5, Path(d)))
            self.assertEqual(len(rows), 2)
            self.assertEqual(summarize(rows)["rms"], 0)
            total = summarize(rows, True)
            self.assertEqual(total["absolute_bytes"], sum(2*r["absolute_bytes"] for r in rows))
            self.assertGreater(total["savings_pct"], 0)
            self.assertLess(total["savings_pct"], 50)
            with self.assertRaises(ValueError):
                study(pairs[:1], "short", "unknown", 3, 5, Path(d))

    def test_report(self):
        import csv
        import io
        import json
        from contextlib import redirect_stdout
        from scripts.redundancy import report

        frames = np.zeros((2, 3, 352, 640), "u1")
        with TemporaryDirectory() as d:
            out = Path(d)
            pairs = [(i, frames, x) for i, x in enumerate([self.x, self.x, -self.x])]
            rows = study(pairs, "clip", "static", 0, 3, out)
            rows[1]["scene"] = "cut"
            with (out / "pairs.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            with redirect_stdout(io.StringIO()):
                report(out)
            result = json.loads((out / "summary.json").read_text())
            self.assertEqual(result["stream"]["transitions"], 2)
            self.assertEqual(result["cut"]["relative_l2"], 2)
            self.assertEqual(result["static"]["rms"], 0)
            self.assertEqual(np.load(out / "clip.npy").shape, (2, 11, 20))
            for r in rows:
                self.assertTrue((out / r["image"]).exists())
                self.assertIn(r["image"], (out / "index.html").read_text())
