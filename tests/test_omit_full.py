from copy import deepcopy
import unittest
from scripts.omit_full import POLICIES,verify


class Coverage(unittest.TestCase):
    def setUp(self):
        self.q=[dict(video="a",id="one",pair_count=2,options=2)]
        runs={}
        for name in POLICIES:
            n=220 if name=="fresh" else 21
            runs[name]=dict(name=name,counts=[220,n],calls=[[2,220+n,240+n,3]],
                answers=[["one",2,240+n,55,1,[0,1]]],kv=n+240)
        self.row=dict(target=3520,revision="abc",video="a",runs=runs)

    def test_ok(self):
        verify(self.row,self.q,"abc")

    def test_corrupt(self):
        for key,value in (("counts",[220,60]),("answers",[]),("kv",40),
                          ("answers",[["one",2,261,55,1,[1,1]]]),
                          ("answers",[["one",2,261,54,1,[0,1]]])):
            row=deepcopy(self.row)
            row["runs"]["random"][key]=value
            with self.assertRaises(ValueError):
                verify(row,self.q,"abc")
