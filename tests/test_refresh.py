"""Rules of the refresh comparison that need no GPU or video."""
import unittest
from collections import defaultdict

from scripts import questions
from scripts.streamingbench import pairs
from streamvl.video import latest_samples


class TestRefresh(unittest.TestCase):
    def test_two_newest_past_samples(self):
        self.assertEqual(latest_samples(7, 2), (12, 13))      # 6.0 and 6.5 s
        self.assertEqual(latest_samples(6.01, 2), (11, 12))   # 5.5 and 6.0 s
        with self.assertRaises(ValueError):
            latest_samples(.5, 2)

    def test_never_future_and_never_before_what_is_remembered(self):
        for hundredths in range(500, 30000, 7):
            now = hundredths / 100
            first, last = (i / 2 for i in latest_samples(now, 2))
            self.assertLess(last, now)
            self.assertGreaterEqual(last, now - .5)
            remembered = (2 * pairs(now, .5) - 1) / .5
            # Either there is something newer that follows on, or refresh is skipped.
            self.assertTrue(remembered <= first or remembered == last)

    def test_whole_second_questions_get_the_pair_2_fps_ends_on(self):
        for now in range(5, 1081):
            self.assertEqual(latest_samples(now, 2)[0], 2 * (pairs(now, 2) - 1))


@unittest.skipUnless(questions.OVO_ANNOTATIONS.exists(), "annotations not downloaded")
class TestSelection(unittest.TestCase):
    def test_splits_do_not_overlap(self):
        sizes = defaultdict(int)
        dev, held = questions.ovo(sizes), questions.ovo(sizes, heldout=True)
        self.assertFalse({q["video"] for q in dev} & {q["video"] for q in held})
        self.assertFalse(any(questions.ovo_held_out(q["video"]) for q in questions.questions("ovo")))
        for source in ("sb101", "sb201"):
            self.assertTrue(all(int(q["video"]) % 5 for q in questions.questions(source)))

    def test_every_question_is_well_formed(self):
        for source in ("ovo", "sb101", "sb201"):
            items = questions.questions(source)
            self.assertEqual(len({q["id"] for q in items}), len(items))
            for q in items:
                self.assertTrue(5 <= q["time"] <= 1080)
                self.assertNotIn(q["answer"], q["wrong"])
                self.assertTrue(1 <= len(q["wrong"]) <= 4)
