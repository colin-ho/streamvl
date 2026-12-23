"""Isolate language prefill on identical 2 FPS visual features."""
import json
import statistics
import time
from refresh_eval import questions, path, pairs
from prefill_chunks import chunks, append_group_batch
from streamingbench import decode_grid
from accuracy import Engine, MemorySession, Scorer
import torch

SIZES = (1, 4, 8, 16)


def trial(engine, scorer, qs, features, grid, size, trace):
    session = MemorySession(engine, fps=2, max_pairs=1)
    session.grid = grid
    positions, answers, states = [], [], []
    if trace:
        extend = session.state.extend
        def record(embeds, pos, advance):
            positions.append((pos + session.state.next_position).cpu())
            return extend(embeds, pos, advance)
        session.state.extend = record
    elapsed = calls = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for q in qs:
        target = pairs(q["time"], 2)
        start = time.perf_counter()
        for indices in chunks(session.newest + 1, target, size):
            append_group_batch(session, indices, features[indices.start:indices.stop])
            torch.cuda.synchronize()
            calls += 1
        elapsed += time.perf_counter() - start
        assert session.newest + 1 == target
        states.append((session.state.length, session.state.next_position, session.latest_stamp))
        prompt = (f"Question time: {q['time']:g} seconds. Latest video pair: "
                  f"{session.latest_stamp}. {q['question']}")
        answers.append(scorer.ask(session, q, prompt))
    if trace:
        del session.state.extend
    return dict(seconds=elapsed, calls=calls, peak_gb=torch.cuda.max_memory_allocated()/1e9,
                states=states, answers=answers, positions=torch.cat(positions, -1) if trace else None)


@torch.inference_mode()
def main():
    engine = Engine()
    scorer = Scorer(engine)
    print(torch.cuda.get_device_name(), flush=True)
    for source, video, end in [("sb101", "101", 86), ("ovo", "AutoEvalMetaData/101.mp4", 57),
                               ("ovo", "AutoEvalMetaData/106.mp4", 174)]:
        qs = sorted((q for q in questions(source) if q["video"] == video and q["time"] <= end),
                    key=lambda q: q["time"])
        n = pairs(qs[-1]["time"], 2)
        frames = decode_grid(path(qs[0]), n*2, 2)
        enc = MemorySession(engine, fps=2, max_pairs=1)
        features = [enc._encode_pair(frames[i:i+2])[0] for i in range(0, len(frames), 2)]
        del frames
        print("Tracing", video, n, len(qs), flush=True)
        traces = {k: trial(engine, scorer, qs, features, enc.grid, k, True) for k in SIZES}
        ref = traces[1]
        for k, result in traces.items():
            if result["states"] != ref["states"] or not torch.equal(result["positions"], ref["positions"]):
                raise RuntimeError(f"position mismatch at {video} chunk {k}")
        times = {k: [] for k in SIZES}
        for order in (SIZES, SIZES[::-1]):
            for k in order:
                t = trial(engine, scorer, qs, features, enc.grid, k, False)
                assert t["answers"] == traces[k]["answers"]
                times[k].append(t["seconds"])
                a, b = ref["answers"], t["answers"]
                deltas = [abs(x-y) for u,v in zip(a,b) for l,r in zip(u["letter_logits"],v["letter_logits"])
                          for x,y in zip(l,r)]
                changes = sum(x != y for u,v in zip(a,b) for x,y in zip(u["chosen"],v["chosen"]))
                print("BENCH", json.dumps(dict(video=video, size=k, groups=n, questions=len(qs),
                      calls=t["calls"], peak_gb=t["peak_gb"], seconds=t["seconds"],
                      diff_choices=changes, choices=sum(len(u["chosen"]) for u in a),
                      diff_scores=sum(u["score"]!=v["score"] for u,v in zip(a,b)),
                      logit_max=max(deltas), logit_mean=statistics.mean(deltas))), flush=True)
        del features


if __name__ == "__main__":
    main()
