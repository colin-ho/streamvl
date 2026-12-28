"""Multiple-choice scoring. A question is asked once per option, with the options rotated so a
preference for one letter can't help, and the answer is the most likely letter.
"""
import torch

from streamvl.memory import LanguageState

LETTERS = "ABCDE"
SHORT = " Answer in one short sentence."


def rotations(item):
    """Yield (prompt options text, index of the correct letter)."""
    options = [item["answer"], *item["wrong"]]
    for shift in range(len(options)):
        order = options[shift:] + options[:shift]
        lines = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, order))
        yield f"\n{lines}\nAnswer with the letter only.", order.index(item["answer"]), order


class Scorer:
    def __init__(self, engine):
        self.engine = engine
        encode = lambda t: engine.processor.tokenizer(t, add_special_tokens=False)["input_ids"]
        ids = [encode(l) for l in LETTERS]
        assert all(len(i) == 1 for i in ids)
        self.letters, self.encode = torch.tensor([i[0] for i in ids], device="cuda"), encode

    def _logits(self, session, ids, count):
        saved = session.state.save() if session.state.length else None
        hidden = session.extend_text(ids)[:, -1]
        logits = self.engine.model.lm_head(hidden)[0, self.letters[:count]].float().tolist()
        if saved:
            session.state.restore(saved)
        return logits

    def ask(self, session, item, question, blind=False):
        """The option chosen in each rotation, and the share that were correct."""
        chosen, right, all_logits = [], 0, []
        for options, answer, order in rotations(item):
            if blind:
                session.state = LanguageState(self.engine)
                text = self.engine.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": question + options}]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([self.encode(text)], device="cuda")
            else:
                ids = session.question_ids(question + options)
            logits = self._logits(session, ids, len(order))
            all_logits.append(logits)
            choice = logits.index(max(logits))
            chosen.append(order[choice])
            right += choice == answer
        return {"score": right / len(chosen), "chosen": chosen, "letter_logits": all_logits}
