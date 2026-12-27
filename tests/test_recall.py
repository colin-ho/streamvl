import unittest
from scripts.recall import BLOCK, CLIPS, LATE, SOON, TIED, blocks, scoped, slot, source
from scripts.streamingbench import pairs


def clip(name, *times):
    return {name: [dict(id=f"{name}{t}", video=name, time=t, question="Q?") for t in times]}


class Recall(unittest.TestCase):
    def test_blocks_hold_every_clip_once_within_limits(self):
        groups = {}
        for i in range(40):
            groups |= clip(f"{'abcd'[i % 4]}/{i}", 5 + 4.3 * i)
        got = blocks(groups)
        self.assertEqual(sorted(v for b in got for v in b), sorted(groups))
        for b in got:
            self.assertLessEqual(len(b), CLIPS)
            self.assertLessEqual(sum(slot(groups[v]) for v in b), BLOCK)
            self.assertEqual(len(set(map(source, b))), len(b))

    def test_slots_line_up_at_one_fps(self):
        for tenths in range(50, 1800):
            qs = clip("a/1", tenths / 10)["a/1"]
            self.assertEqual(slot(qs) % 2, 0)
            self.assertLessEqual(pairs(tenths / 10, 1), slot(qs) // 2)
            self.assertLessEqual(pairs(tenths / 10, 2), slot(qs))
        self.assertEqual((SOON % 2, LATE % 2), (0, 0))

    def test_half_the_tokens_stay_inside_the_window(self):
        self.assertLess((BLOCK + LATE) * (124 + 11) + 1000, 262_144)
        self.assertLess((BLOCK + LATE) // 2 * (220 + 11) + 1000, 262_144)

    def test_scope_names_the_clip_and_keeps_the_question(self):
        q = scoped(dict(time=12.5, question="Where is it?"), 100, 700)
        self.assertEqual(q["time"], 700)
        self.assertEqual(q["question"], "This question is about the video between 100 and 112.5 seconds. Where is it?")

    def test_wording_tied_to_the_asking_time(self):
        self.assertTrue(TIED.search("What is shown right now?"))
        self.assertFalse(TIED.search("What adjustment did the person make?"))


if __name__ == "__main__":
    unittest.main()
