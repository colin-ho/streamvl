"""CPU checks for multiple-choice scoring."""
from scripts.scoring import rotations


def test_rotations_put_the_answer_at_every_letter():
    item = dict(answer="a pan", wrong=["a cup", "a knife", "a towel"])
    seen = []
    for text, answer, order in rotations(item):
        assert order[answer] == item["answer"]
        assert f"{'ABCD'[answer]}. {item['answer']}" in text
        seen.append(answer)
    assert sorted(seen) == [0, 1, 2, 3]
