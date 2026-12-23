import json
import unittest
from scripts.trace_report import records, summarize


class TraceTest(unittest.TestCase):
    def trial(self, i, name):
        chunk = dict(tokens=5, prefix=0, lm=20, pack=3, bench={"kernel":10} if name=="first" else {})
        row = dict(i=i, label=name, count=1, profile={} if i==1 else None,
                   prefill=.025, wall=.1, same_logits=True, same_scores=True)
        return ["CHUNKS "+json.dumps([i,name,0,[chunk]]), "TRACE "+json.dumps(row)]

    def test_missing_chunk(self):
        with self.assertRaises(ValueError):
            list(records(self.trial(0,"first")[1:]))

    def test_aggregate(self):
        rows = list(records(line for i in range(8)
            for name in ("first","same","other","dense","warm_fresh","warm_omit")
            for line in self.trial(i,name)))
        result = summarize(rows)
        self.assertNotIn("eviction",result)
        self.assertEqual(result["plain"]["first"]["tune_ms"],70)
        self.assertEqual(result["warm"]["warm_omit"]["lm_ms"],160)
        self.assertAlmostEqual(result["plain"]["same"]["other_ms"],14)
        rows[1]["chunks"][0]["tokens"] += 1
        with self.assertRaises(ValueError):
            summarize(rows)
