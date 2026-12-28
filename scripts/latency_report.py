"""python3 scripts/latency_report.py [<results folder>]

Prints the post's latency, ingestion, memory, caption, stall and scheduling numbers. The
default folder, evals/latency, holds the recordings behind the published ones.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import ROOT, replay_stats

RECORDED = ROOT / "evals/latency"
MODES = ("reference", "fla", "vision", "memory")
SESSIONS = {"VideoSession": "embeddings", "MemorySession": "state"}


def read(file):
    return json.loads(file.read_text())


def asks(folder):
    """Every run of the curve job. A live stream decodes each frame once, as it arrives, so decoding is
    taken out of the two modes that read the video file. It is their first stage, before any other work."""
    runs = [read(f) for f in (folder / "curve").glob("v*.json")]
    for x in (x for r in runs for x in r["rows"]):
        decode = x["stages"].pop("decode_video", 0)
        x["ttft"], x["total"] = x["ttft"] - decode, x["total"] - decode
    return sorted(runs, key=lambda r: (r["end"], r["video"]))


def curve(folder):
    """Per clip and history length, the median TTFT and then whole-answer time of each mode, in milliseconds."""
    return [(r["end"], r["video"], *(median(x[k] for x in r["rows"] if x["mode"] == m)
                                     for k in ("ttft", "total") for m in MODES)) for r in asks(folder)]


def by_length(folder, field="ttft"):
    """The median over every ask at each length, across clips. field: ttft, or total for the whole answer."""
    times = {}
    for r in asks(folder):
        for x in r["rows"]:
            times.setdefault(r["end"], {m: [] for m in MODES})[x["mode"]].append(x[field])
    return {end: {m: median(v) for m, v in got.items()} for end, got in sorted(times.items())}


def captions(folder):
    out = {}
    for kind, name in SESSIONS.items():
        clips = [read(f) for f in sorted((folder / "captions").glob(f"{kind}*.json"))]
        rows = [r for c in clips for r in c["rows"] if r["cap"] == 32]
        longer = read(folder / "captions" / f"long{kind}.json")
        out[name] = dict(captions=len(rows), all_finished=all(r["eos"] for r in rows),
                         first_token_ms=median(r["ttft"] for r in rows),
                         token_gap_ms=median(s for r in rows for s in r["steps"]),
                         complete_ms=median(r["wall"] for r in rows),
                         ingest_first_minute_ms=mean(s["total"] for c in clips for s in c["samples"]),
                         ingest_ten_minutes_ms=mean(s["total"] for s in longer["samples"]),
                         memory={t: s for t, s in longer["snap"].items()})
    return out


def stall(folder):
    """The first run of each backend: its lengths hadn't been seen before."""
    out = {}
    for r in read(folder / "stall.json")["rows"]:
        out.setdefault(r["kind"], dict(new_ms=median(r["new"]), repeat_ms=median(r["repeat"])))
    return out


def scheduling(folder, cap):
    out = {}
    for run in read(folder / f"realtime-{cap}.json")["runs"]:
        s = replay_stats(run)
        out[run["policy"]] = dict(
            questions=len(run["questions"]), ttft_ms=median(s["ttft_ms"]), max_ttft_ms=max(s["ttft_ms"]),
            max_pair_delay_ms=max(s["pair_delay_ms"]), max_age_s=s["lag_s"]["max"],
            max_token_gap_ms=max(s["token_gap_ms"]), dropped=run["dropped"], texts=[q["text"] for q in run["questions"]])
    return out


def starts(folder):
    rows = read(folder / "starts.json")["rows"]
    return {k: median(r["ttft_ms"] for r in rows if r["kind"] == k) for k in ("file", "decoded", "embeddings", "state")}


def sampling(folder):
    rows = read(folder / "sampling.json")
    return {(fps, mark): {k: median(r[k] for r in rows if (r["fps"], r["mark"]) == (fps, mark))
                          for k in ("ms_per_second", "ttft")}
            for fps, mark in sorted({(r["fps"], r["mark"]) for r in rows})}


def main(folder):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["history_seconds", "video", *(f"{m}_median_{k}_ms" for k in ("ttft", "complete") for m in MODES)])
    out.writerows([a, b, *(round(x, 3) for x in ms)] for a, b, *ms in curve(folder))
    show = lambda d: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}
    for name, field in (("first token", "ttft"), ("complete answer", "total")):
        for end, got in by_length(folder, field).items():
            print(f"median {name} at {end} s", show(got))
    for name, got in captions(folder).items():
        memory = got.pop("memory")
        print(name, show(got))
        for t, s in memory.items():
            print(f"  {t} s, MiB:", {k: round(v / 2**20, 1) for k, v in s.items()})
    for kind, got in stall(folder).items():
        print("attention,", kind, show(got))
    for cap in (64, 240):
        for policy, got in scheduling(folder, cap).items():
            got.pop("texts")
            print(f"long answers capped at {cap}, {policy}", show(got))
    print("starting from", show(starts(folder)))
    for (fps, mark), got in sampling(folder).items():
        print(f"{fps} fps, {mark} s in", show(got))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDED)
