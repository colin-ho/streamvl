import json
from pathlib import Path
import tempfile
import unittest
from scripts.check_resume import POLICIES, recover


class Recovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.output = root / "sb101.jsonl"
        self.ref = root / "reference"
        self.args = self.output, self.ref, "abc", "sb101", 2
        self.videos = []
        with self.ref.open("w") as f:
            for video in ("101", "102"):
                fields = dict(video=video, commit="abc", revision="weights")
                f.write(json.dumps(dict(fields, source="sb101", id=video, said="", strategy="2 fps")) + "\n")
                self.videos.append("".join(json.dumps(dict(fields, policy=p, **row)) + "\n"
                                           for p in POLICIES for row in
                                           [dict(type="answer", id=video), dict(type="stream")]))

    def test_interrupted_video(self):
        first, second = self.videos
        partial = first + second[:230]
        self.output.write_text(partial)
        self.assertEqual(recover(*self.args), 1)
        self.assertEqual(self.output.read_text(), first)
        self.assertEqual(next(self.output.parent.glob("*.partial-*")).read_text(), partial)
        self.output.write_text(first + second)
        self.assertEqual(recover(*self.args), 2)

    def test_fail_closed(self):
        for invalid in [self.videos[0]*2, self.videos[0].replace("abc", "other"), self.videos[1]]:
            self.output.write_text(invalid)
            with self.assertRaises(ValueError):
                recover(*self.args)
            self.assertEqual(self.output.read_text(), invalid)

    def test_batched_accuracy_reference(self):
        self.ref.write_text(self.ref.read_text().replace('"said": ""', '"mc_only": true, "prefill_groups": 4'))
        self.output.write_text(self.videos[0])
        with self.assertRaises(ValueError):
            recover(*self.args)
        self.output.write_text(self.videos[0].replace('"abc"', '"abc", "prefill_groups": 4'))
        self.assertEqual(recover(*self.args), 1)
