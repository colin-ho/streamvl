import unittest
from scripts.budget import BUDGET, batches


class Scheduling(unittest.TestCase):
    def test_flushes(self):
        self.assertEqual(list(batches(0,[220,0,220],target=880)),[range(3)])
        self.assertEqual(list(batches(3,[],target=880)),[])
        self.assertEqual(list(batches(3,[0,0],target=880)),[range(3,5)])
        self.assertEqual(list(batches(5,[200]*6,target=880)),[range(5,10),range(10,11)])

    def test_dense(self):
        for target in BUDGET:
            self.assertEqual(list(batches(1,[220]*45,target=target)),
                             list(batches(1,[220]*45,groups=target//220)))

    def test_causal(self):
        counts=[0,22,40,220,0,220,77,0,11]*20
        for budget in BUDGET:
            chunks=list(batches(0,counts,target=budget))
            self.assertEqual([n for c in chunks for n in c],list(range(len(counts))))
            for c in chunks[:-1]:
                self.assertLess(sum(counts[c.start:c.stop-1]),budget)
                self.assertGreaterEqual(sum(counts[c.start:c.stop]),budget)

    def test_invalid(self):
        for opts in ({},{"groups":0},{"target":0},{"target":100,"groups":4}):
            with self.assertRaises(ValueError):
                list(batches(0,[220],**opts))

    def test_boundary_validation(self):
        from scripts.budget_report import validate
        # Two groups pending, question, repeated question, then one more group.
        r=dict(counts=[220,0,22],calls=[[2,220,232,1],[1,22,28,1]],
               answers=[["a",2,232,80,0,[]],["b",2,232,80,0,[]],["c",3,260,99,1,[]]])
        validate(r,dict(target=880))
        r["calls"]=[[3,242,260,1]]
        with self.assertRaises(ValueError):
            validate(r,dict(target=880))
