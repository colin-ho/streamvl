"""Time accuracy-only vs legacy evaluation on identical prefixes, with frozen outputs."""
import json
import tempfile
import time
from pathlib import Path


def compare(reference, candidate):
    expected = {r["id"]: r for r in reference}
    if len(expected) != len(reference) or sorted(expected) != sorted(r["id"] for r in candidate):
        raise ValueError("question IDs differ or repeat")
    for row in candidate:
        if not row["mc_only"] or any(k in row for k in ("said", "step_ms", "ttft_ms", "complete_ms")):
            raise ValueError("accuracy-only run generated text or timing fields")
        for key in ("letter_logits", "chosen", "right", "score", "pair_count", "history_tokens"):
            if row[key] != expected[row["id"]][key]:
                raise ValueError(f"{row['id']}: mismatch in {key}")


def main():
    import torch
    from refresh_eval import evaluate, questions
    print(torch.cuda.get_device_name(), flush=True)
    times = [0., 0.]
    with tempfile.TemporaryDirectory() as tmp:
        for source in ("sb101", "ovo"):
            items = questions(source)
            selected = sorted({q["video"] for q in items})[:2]
            sample = [q for q in items if q["video"] in selected]
            # Compile once outside the measured runs, then reverse the order on set two.
            if source == "sb101":
                evaluate([min(sample, key=lambda q: q["time"])], Path(tmp)/"warm", "warm", True)
            outputs = {}
            for mc in ((False, True) if source == "sb101" else (True, False)):
                output = Path(tmp) / f"{source}-{mc}.jsonl"
                start = time.monotonic()
                evaluate(sample, output, "check", fast_only=True, mc_only=mc, chunk_size=1)
                elapsed = time.monotonic() - start
                times[mc] += elapsed
                outputs[mc] = [json.loads(line) for line in output.read_text().splitlines()]
                print(f"{source} mc_only={mc} {elapsed:.2f}s", flush=True)
            compare(outputs[False], outputs[True])
            assert len(outputs[True]) == len(sample)
            print(f"{source} EXACT on {len(sample)} questions", flush=True)
    print(f"Combined legacy={times[0]:.2f}s MC={times[1]:.2f}s speedup={times[0]/times[1]:.3f}x")


if __name__ == "__main__":
    main()
