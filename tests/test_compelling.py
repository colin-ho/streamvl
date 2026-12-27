import unittest
from scripts.compelling import LEVELS, needed, sampled_frames, union
from scripts.streamingbench import pairs
from streamvl.video import latest_samples


class Compelling(unittest.TestCase):
    def test_sampled_frames_come_before_the_question(self):
        for tenths in range(50, 700):
            at = tenths / 10
            for fps in (1, .5):
                n = pairs(at, fps)
                self.assertGreater(n, 0)
                last = sampled_frames(n - 1, fps)[1]
                self.assertLess(last / 2, at)
                self.assertLess(last, needed(at))
                remembered = (2 * (n - 1) + 1) / fps
                self.assertEqual(last / 2, remembered)
                late = [i / 2 for i in latest_samples(at, 2)]
                if late[1] > remembered:  # otherwise the newest pair is already there
                    self.assertGreaterEqual(late[0], remembered)
            self.assertLessEqual(2 * pairs(at, 2), needed(at) + 1)

    def test_one_fps_uses_whole_seconds(self):
        self.assertEqual(sampled_frames(0, 1), [0, 2])
        self.assertEqual(sampled_frames(3, 1), [12, 14])
        self.assertEqual(sampled_frames(1, .5), [8, 12])

    def test_union_counts_overlap_once(self):
        self.assertEqual(union([(0, 2), (1, 3), (5, 6)]), 4)

    def test_levels_sit_on_either_side_of_the_window(self):
        most = 60 * 230 + 400
        self.assertLess(LEVELS[2] * 230 + most, 262_144)
        self.assertGreater(LEVELS[3] * 230, 262_144)
        self.assertLess(LEVELS[3] * 134 + 60 * 134 + 400, 262_144)


if __name__ == "__main__":
    unittest.main()
