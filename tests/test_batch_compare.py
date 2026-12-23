import unittest
from scripts.batch_compare import compare


class CompareTest(unittest.TestCase):
    row = dict(type="answer", id="x", policy="p", groups=10, score=0,
               letter_logits=[[1, 2, 3], [2, 1, 0]])
    expected = {("x", "p")}

    def test_wrong_to_wrong(self):
        alt = dict(self.row, letter_logits=[[1, 4, 3], [2, 1, 0]])
        r = compare([self.row], [alt], self.expected)
        self.assertEqual((r["flips"], r["score_changes"], r["rotations"]), (1, 0, 2))
        self.assertEqual((r["abs_sum"], r["abs_max"]), (2, 2))

    def test_bad_pairing(self):
        for rows in ([], [self.row]*2, [dict(self.row, groups=11)],
                     [dict(self.row, letter_logits=[[1, 2, 3]])]):
            with self.assertRaises(ValueError):
                compare([self.row], rows, self.expected)


class ReportTest(unittest.TestCase):
    def test_total_time_and_weighted_score(self):
        from scripts.batch_report import summarize
        def block(videos, n, rotations, order):
            stats = dict(answers=n*4, rotations=rotations, flips=0, changed=[],
                         score_changes=0, score1=n*2, score4=n*2,
                         abs_sum=0, abs_max=0, logits=rotations*4)
            runs = [dict(size=k, seconds=n/k, peak_gb=n, reserved_gb=n+1) for k in order]
            return dict(videos=list(videos), questions=n, comparison=stats, runs=runs)
        rows = [block(range(4), 17, 272, [1,4]), block(range(4,9), 23, 356, [4,1])]
        result = summarize(rows)
        self.assertEqual(result["speedup"], 4)
        self.assertEqual(result["by_size"][4]["accuracy"], 0.5)
        self.assertEqual(result["by_size"][1]["peak_gb"], 23)
        with self.assertRaises(ValueError):
            summarize(rows[:1])
