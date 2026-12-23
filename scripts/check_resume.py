"""Validate the original reference and recover only complete confirmation videos."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import time

if __package__:
    from .prefill_chunks import check_size
else:
    from prefill_chunks import check_size

POLICIES = ("cosine 0.90", "cosine 0.80", "random 0.80 seed 0", "every 2nd group")


def recover(output, reference, commit, source, expected):
    groups = defaultdict(list)
    seen = set()
    revisions = set()
    size = None
    with reference.open() as f:
        for line in f:
            r = json.loads(line)
            size = check_size(r, size)
            if (r["strategy"] != "2 fps" or r["source"] != source or r["commit"] != commit
                    or r["id"] in seen or ("said" not in r and not r.get("mc_only"))):
                raise ValueError("incompatible baseline")
            seen.add(r["id"])
            revisions.add(r["revision"])
            groups[r["video"]].append(r["id"])
    if len(seen) != expected or len(revisions) != 1:
        raise ValueError("incomplete or mixed reference")
    if not output.exists():
        return 0

    videos = sorted(groups)
    finished = 0
    boundary = 0
    counts = Counter()
    with output.open("rb") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                if f.read(1):
                    raise ValueError("unexpected interior corruption")
                break
            row = json.loads(line)
            check_size(row, size)
            if (finished >= len(videos) or row["video"] != videos[finished]
                    or row["commit"] != commit or row["revision"] not in revisions):
                raise ValueError("unexpected video order or revision")
            if not counts:
                wanted = {(p, "answer", q) for q in groups[row["video"]] for p in POLICIES}
                wanted.update((p, "stream", None) for p in POLICIES)
            key = row["policy"], row["type"], row.get("id")
            if key not in wanted or counts[key]:
                raise ValueError("unexpected or repeated result")
            counts[key] += 1
            if len(counts) == len(wanted):
                finished += 1
                boundary = f.tell()
                counts.clear()
    if boundary != output.stat().st_size:
        backup = output.with_suffix(f".partial-{time.time_ns()}")
        shutil.copyfile(output, backup)
        tmp = output.with_suffix(".recovered")
        with backup.open("rb") as src, tmp.open("wb") as dst:
            dst.write(src.read(boundary))
        tmp.replace(output)
        print(f"Preserved interrupted output at {backup}", flush=True)
    print(f"{source}: verified {finished}/{len(videos)} completed videos", flush=True)
    return finished


if __name__ == "__main__":
    import sys
    folder, revision, dataset = sys.argv[1:]
    root = Path(folder)
    recover(root / f"{dataset}.jsonl", root / f"baseline-{dataset}.jsonl",
            revision, dataset, {"sb101": 198, "ovo": 953}[dataset])
