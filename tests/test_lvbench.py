import unittest
from scripts.lvbench import evidence, parse, select


def video(*qa, minutes=60, key="abcdefghijk"):
    return dict(key=key, type="tv", video_info=dict(duration_minutes=minutes),
                qa=[dict(uid=str(i), question=q, answer="B", question_type=["x"], time_reference=t)
                    for i, (q, t) in enumerate(qa)])


Q = "What is it?\n(A) one\n(B) two\n(C) three\n(D) four"


class LVBench(unittest.TestCase):
    def test_times(self):
        self.assertEqual(evidence("04:45-05:49"), (285, 349))
        self.assertEqual(evidence("1:00:00-1:00:05"), (3600, 3605))
        self.assertIsNone(evidence("None"))
        self.assertIsNone(evidence("05:00-04:00"))

    def test_options(self):
        self.assertEqual(parse(dict(question=Q, answer="B", uid="1")), ("What is it?", "two", ["one", "three", "four"]))

    def columns(self, reference, minutes=60, length=None, question=Q):
        v = video((question, reference), minutes=minutes)
        return [(r["column"], r["time"]) for r in select([v], {v["key"]: length or minutes * 60})]

    def test_asked_after_the_last_second_of_evidence_and_25_minutes_later(self):
        self.assertEqual(self.columns("04:45-05:49"), [("now", 350), ("later", 1850)])
        self.assertEqual(self.columns("38:14-38:14"), [("recent", 2295)])

    def test_limits(self):
        for reference in ("03:00-05:01", "06:50-07:01", "24:00-24:59", "44:30-45:01", "30:00-31:01"):
            self.assertEqual(self.columns(reference), [], reference)
        self.assertEqual(self.columns("06:00-06:30", minutes=31), [])
        self.assertEqual(self.columns("04:00-04:10", question=Q.replace("it?", "it at 04:05?")), [])

    def test_another_cut_of_the_video_is_dropped(self):
        self.assertEqual(self.columns("04:00-04:10", length=3000), [])


if __name__ == "__main__":
    unittest.main()
