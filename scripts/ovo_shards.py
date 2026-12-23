"""Split confirmation by whole videos and restore reference ordering before scoring."""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.check_resume import recover

N = 4


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def assign(reference):
    duration = defaultdict(int)
    for row in reference:
        v = row["video"]
        duration[v] = max(duration[v], row["pair_count"])
    work = [0]*N
    parts = [[] for _ in work]
    for v in sorted(duration, key=lambda v: (-duration[v], v)):
        i = min(range(N), key=work.__getitem__)
        parts[i].append(v)
        work[i] += duration[v]
    return parts, work


def layout(root, commit):
    ref = root / "baseline-ovo.jsonl"
    original = root / "ovo.jsonl"
    # Do not let a partial monolithic result silently overlap a shard.
    if original.exists() and original.stat().st_size:
        raise ValueError("existing unsharded OVO results require reconciliation")
    if recover(root / "sb101.jsonl", root / "baseline-sb101.jsonl", commit, "sb101", 198) != 40:
        raise ValueError("incomplete StreamingBench results")
    reference = list(rows(ref))
    parts, work = assign(reference)
    if sum(map(len, parts)) != 358 or len(reference) != 953:
        raise ValueError("unexpected OVO coverage")
    for i, videos in enumerate(parts):
        subset = [r for r in reference if r["video"] in videos]
        subref = root / f"ref-{i}.jsonl"
        subref.write_text("".join(json.dumps(r)+"\n" for r in subset))
        done = recover(root / f"ovo-{i}.jsonl", subref, commit, "ovo", len(subset))
        print(f"Shard {i}: {len(videos)} videos, {work[i]} pairs, {len(subset)} questions, {done} complete")
    return parts


def worker(root, commit, i):
    from scripts.questions import questions
    from scripts.token_reuse import evaluate
    ref = root / f"ref-{i}.jsonl"
    expected = {r["id"]: r["video"] for r in rows(ref)}
    videos = set(expected.values())
    items = [q for q in questions("ovo") if q["video"] in videos]
    if len(items) != len(expected) or {q["id"]:q["video"] for q in items} != expected:
        raise ValueError("shard differs from reference")
    out = root / f"ovo-{i}.jsonl"
    done = recover(out, ref, commit, "ovo", len(items))
    if done != len(videos):
        evaluate(items, out, commit, "confirm", prefill_groups=1)
    if recover(out, ref, commit, "ovo", len(items)) != len(videos):
        raise ValueError("incomplete shard")


def merge(root, commit):
    out = root / "ovo-merged.jsonl"
    groups = defaultdict(list)
    for i in range(N):
        ref = root / f"ref-{i}.jsonl"
        shard = root / f"ovo-{i}.jsonl"
        data = list(rows(ref))
        if recover(shard, ref, commit, "ovo", len(data)) != len({r["video"] for r in data}):
            raise ValueError("incomplete shard")
        for row in rows(shard):
            groups[row["video"]].append(row)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for v in sorted(groups):
            for r in groups[v]:
                print(json.dumps(r), file=f)
    if recover(tmp, root / "baseline-ovo.jsonl", commit, "ovo", 953) != 358:
        raise ValueError("incomplete merge")
    tmp.replace(out)


if __name__ == "__main__":
    action, folder, revision, *args = sys.argv[1:]
    root = Path(folder)
    if action == "worker":
        worker(root, revision, int(args[0]))
    else:
        {"layout":layout, "merge":merge}[action](root, revision)
