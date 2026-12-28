"""CPU checks for accuracy-only mode."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.refresh_eval import completed_videos


class TestAccuracyOnly(unittest.TestCase):
    def test_separate_checkpoints(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "rows.jsonl"
            self.assertEqual(completed_videos(p, True), set())
            for mode in (True, False):
                row = {"video": "101"}
                if mode:
                    row.update(mc_only=True)
                p.write_text(json.dumps(row) + "\n")
                self.assertEqual(completed_videos(p, mode), {"101"})
                with self.assertRaises(ValueError):
                    completed_videos(p, not mode)
