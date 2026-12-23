import unittest
from scripts.flash_report import compare, MODES


class FlashReport(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for i in range(8):
            for mode in MODES:
                for backend in ("auto","flash"):
                    self.rows.append(dict(backend=backend,video=i,mode=mode,groups=4,
                        first_tokens=643+i,linear=12,kv=84,visual=620,first_ms=10+i,
                        prefill=.3,seconds=.6,peak=100,answers=[dict(id=i,kind="recall",
                        position=120,length=643+i,score=0,logits=[[1,2,3]])]))

    def test_choice_change_with_unchanged_score(self):
        self.rows[-1]["answers"][0]["logits"]=[[1,4,3]]
        out=compare(self.rows)
        self.assertEqual(out["differences"]["random"]["flips"],[[7,0]])
        self.assertEqual(out["novel_medians"]["auto"],14)

    def test_different_prefix(self):
        self.rows[-1]["first_tokens"]+=1
        with self.assertRaises(ValueError):
            compare(self.rows)
