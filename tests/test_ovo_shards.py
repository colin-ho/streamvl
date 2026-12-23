import json
from pathlib import Path
import tempfile
import unittest
from scripts.ovo_shards import assign, layout, merge, rows
from scripts.check_resume import POLICIES


class Sharding(unittest.TestCase):
    def test_balanced_disjoint_deterministic(self):
        data = [dict(video=str(i), pair_count=d) for i in range(1, 21) for d in (1, i)]
        parts, cost = assign(data)
        self.assertEqual((parts, cost), assign(reversed(data)))
        self.assertEqual(sorted(int(v) for p in parts for v in p), list(range(1, 21)))
        self.assertEqual(sum(cost), 210)
        self.assertEqual(cost, [54, 53, 52, 51])

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def simulate(ref, output):
                with output.open("w") as f:
                    grouped = {}
                    for row in rows(ref):
                        grouped.setdefault(row["video"], []).append(row["id"])
                    for v in sorted(grouped):
                        for p in POLICIES:
                            fields = dict(policy=p, commit="a", revision="b", video=v)
                            for q in grouped[v]:
                                print(json.dumps(dict(fields, type="answer", id=q)), file=f)
                            print(json.dumps(dict(fields, type="stream")), file=f)
            for s, n, videos in [("sb101",198,40),("ovo",953,358)]:
                ref = root / f"baseline-{s}.jsonl"
                with ref.open("w") as f:
                    for i in range(n):
                        print(json.dumps(dict(id=str(i),source=s,video=str(i%videos),pair_count=i+1,
                                              strategy="2 fps",said="",commit="a",revision="b")),file=f)
            simulate(root/"baseline-sb101.jsonl", root/"sb101.jsonl")
            layout(root,"a")
            for i in range(4):
                simulate(root/f"ref-{i}.jsonl", root/f"ovo-{i}.jsonl")
            merge(root,"a")
            self.assertEqual(sum(1 for _ in rows(root/"ovo-merged.jsonl")),4*(953+358))
            (root/"ovo-2.jsonl").write_text("")
            with self.assertRaises(ValueError):
                merge(root,"a")
