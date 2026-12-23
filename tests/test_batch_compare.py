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
