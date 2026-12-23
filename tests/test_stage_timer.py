import unittest
from scripts.stage_timer import StageTimer


class TimingTest(unittest.TestCase):
    def test_overlap_and_repeated_stages(self):
        ticks = iter([0, .1, .5, .6, .8, .9])
        drains = []
        t = StageTimer(lambda: drains.append(True), lambda: next(ticks))
        t.start()
        t.mark("decode_wait")
        for _ in range(2):
            t.encode(dict(vision=100, preprocess=50, transfer=10))
        t.mark("encode_wall", drain=True)
        t.mark("qa")
        t.mark("qa")
        t.finish("a", 2, 2, 3000)
        r = t.rows[0]
        self.assertEqual(len(drains), 3)
        self.assertAlmostEqual(r["ms"]["encode_other"], 80)
        self.assertAlmostEqual(r["ms"]["qa"], 300)
        self.assertAlmostEqual(sum(r["ms"].values()), 900)
        self.assertEqual(r["decode_worker_ms"], 3000)

    def test_overcount_fails(self):
        t = StageTimer(lambda: None, lambda: 0)
        t.start()
        t.encode({"vision": 5})
        t.mark("encode_wall")
        with self.assertRaises(ValueError):
            t.finish("a", 1, 1, 0)

    def test_wall_weighted_totals(self):
        from scripts.profile_report import summarize
        sample = dict(exact_match=True, seconds={"profile": 1},
                      videos=[dict(ms={"qa": 30}), dict(ms={"qa": 300, "vision": 600})])
        totals, total = summarize(sample)
        self.assertEqual(total, 1000)
        self.assertEqual(totals["outside_video_loop"], 70)
        self.assertEqual(totals["qa"], 330)
        sample["exact_match"] = False
        with self.assertRaises(ValueError):
            summarize(sample)
