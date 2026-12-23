"""CPU checks for accuracy-only mode and benchmark comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.refresh_eval import completed_videos
from scripts.mc_check import compare


class TestAccuracyOnly(unittest.TestCase):
    def test_separate_checkpoints(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "rows.jsonl"
            self.assertEqual(completed_videos(p, True), set())
            for mode in (True, False):
                row = {"video": "101"}
                if mode:
                    row.update(mc_only=True, prefill_groups=4)
                p.write_text(json.dumps(row) + "\n")
                self.assertEqual(completed_videos(p, mode), {"101"})
                with self.assertRaises(ValueError):
                    completed_videos(p, not mode)

    def test_parity_requires_identical_logits_and_coverage(self):
        row = dict(id="q", letter_logits=[[1., 0.]], chosen=["a"], right=[True],
                   score=1., pair_count=4, history_tokens=900)
        candidate = dict(row, mc_only=True)
        compare([row], [candidate])
        for changed in ([], [candidate, candidate], [dict(candidate, said="a")],
                        [dict(candidate, letter_logits=[[1.01, 0.]])]):
            with self.assertRaises(ValueError):
                compare([row], changed)
