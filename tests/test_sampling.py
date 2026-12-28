from scripts.sampling import union


def test_union_counts_overlap_once():
    assert union([(0, 2), (1, 3), (5, 6)]) == 4
