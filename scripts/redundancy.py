"""Compare each visual embedding with the one at the same position in the previous pair. No questions.

The default clips come from `fetch_videos.py sb201`.
"""
import argparse
import csv
import html
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.streamingbench import video

SCENES = ("static", "camera", "object", "cut", "mixed", "unknown")
GRID = (11, 20)


def words(x):
    """View exact BF16 values widened to float32 as their original 16 bits."""
    bits = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    if not np.isfinite(x).all() or (bits & 65535).any():
        raise ValueError("expected finite BF16 embeddings")
    return (bits >> 16).astype("<u2")


def packed(x):
    # Separate byte planes identically for absolute and XOR streams.
    planes = np.ascontiguousarray(x).view("u1").reshape(-1, x.itemsize).T
    return zlib.compress(planes.tobytes(), 1)


def compare(prev, cur):
    if cur.shape != prev.shape or cur.shape[0] != np.prod(GRID):
        raise ValueError("expected corresponding 11 x 20 grids")
    lengths = np.linalg.norm(cur, axis=1) * np.linalg.norm(prev, axis=1)
    if np.any(lengths == 0):
        raise ValueError("cosine undefined for zero token")
    cos = np.clip(np.sum(prev * cur, axis=1) / lengths, -1, 1)
    diff = cur - prev
    p50, p95, p99 = np.percentile(np.abs(diff), [50, 95, 99])
    return dict(cos_mean=float(cos.mean()), cos_p05=float(np.percentile(cos, 5)),
                fraction_ge_099=float((cos >= .99).mean()),
                relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(cur)),
                rms=float(np.sqrt(np.mean(diff ** 2))),
                abs_p50=float(p50), abs_p95=float(p95), abs_p99=float(p99)), cos.reshape(GRID)


def strip(frames):
    return Image.fromarray(np.hstack(frames).transpose(1, 2, 0)).resize((320, 88))


def panel(before, after, cos, path):
    # Black to orange, fixed across every clip.
    intensity = np.clip((1 - cos) / .5, 0, 1)
    rgb = (intensity[..., None] * [255, 145, 35]).astype("uint8")
    image = Image.new("RGB", (816, 88))
    image.paste(before)
    image.paste(after, (328, 0))
    image.paste(Image.fromarray(rgb).resize((160, 88), Image.Resampling.NEAREST), (656, 0))
    image.save(path)


def study(samples, name, scene, start, end, out):
    rows, maps, count = [], [], 0
    prev = before = last = None
    for i, (index, frames, cur) in enumerate(samples):
        if index != start + i or index >= end:
            raise ValueError(f"{name}: unexpected pair {index}")
        count += 1
        codes = words(cur)
        size = len(packed(codes))
        thumb = strip(frames)
        if i == 0:
            initial = size
            initial_fp32 = len(packed(cur))
        else:
            metrics, cos = compare(prev, cur)
            picture = f"{name}-{index}.png"
            panel(before, thumb, cos, out / picture)
            maps.append(cos)
            rows.append(dict(clip=name, second=index, scene=scene, image=picture,
                             **metrics, fp32_bytes=len(packed(cur)), residual_bytes=len(packed(cur - prev)),
                             initial_fp32=initial_fp32 if i == 1 else 0, raw_bytes=codes.nbytes, absolute_bytes=size,
                             xor_bytes=len(packed(codes ^ last)), initial_bytes=initial if i == 1 else 0))
        prev, before, last = cur, thumb, codes
    if not rows or len(rows) != end - start - 1:
        raise ValueError(f"{name}: incomplete clip, expected {end-start} pairs, got {count}")
    np.save(out / f"{name}.npy", np.stack(maps))
    return rows


def summarize(rows, stream=False):
    # Only the complete stream includes keyframes. Scene labels describe transitions.
    first = sum(int(r["initial_bytes"]) for r in rows) if stream else 0
    absolute = first + sum(int(r["absolute_bytes"]) for r in rows)
    delta = first + sum(int(r["xor_bytes"]) for r in rows)
    key = sum(int(r["initial_fp32"]) for r in rows) if stream else 0
    fp32 = key + sum(int(r["fp32_bytes"]) for r in rows)
    residual = key + sum(int(r["residual_bytes"]) for r in rows)
    means = {key: float(np.mean([float(r[key]) for r in rows]))
             for key in ("cos_mean", "fraction_ge_099", "relative_l2", "rms")}
    return dict(transitions=len(rows), **means, absolute_bytes=absolute,
                xor_bytes=delta, fp32_bytes=fp32, residual_bytes=residual,
                fp32_residual_savings_pct=100 * (1 - residual / fp32),
                savings_pct=100 * (1 - delta / absolute))


def report(out):
    with (out / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        if r["scene"] not in SCENES:
            raise ValueError(f"unknown scene {r['scene']}")
        groups[r["scene"]].append(r)
    totals = {"stream": summarize(rows, True), **{k: summarize(v) for k, v in groups.items()}}
    (out / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    with (out / "index.html").open("w") as f:
        f.write("""<!doctype html><meta charset=utf-8><title>StreamVL · Vision changes</title>
<style>body{margin:3em auto;max-width:840px;font:16px system-ui;color:#192d3c}
td,th{padding:6px 12px;text-align:right}img{max-width:100%}figure{margin:24px 0}
figcaption{margin-bottom:6px}th{background:#eaf2fa}</style>
<h1>Visual change at 2 FPS</h1>
<p>Stream totals include the first pair of each clip. Scene rows cover transitions only.
XOR savings use lossless BF16. Arithmetic differences (Δ) use FP32 and may round.
Each compares against its own independently compressed baseline.</p>
<table><tr><th>Scene<th>Changes<th>Mean cosine<th>Cos ≥ .99<th>Relative L2<th>XOR savings<th>Δ savings</tr>""")
        for k, s in totals.items():
            f.write(f'<tr><td>{k}<td>{s["transitions"]}<td>{s["cos_mean"]:.3f}'
                    f'<td>{s["fraction_ge_099"]:.1%}<td>{s["relative_l2"]:.3f}'
                    f'<td>{s["savings_pct"]:.1f}%<td>{s["fp32_residual_savings_pct"]:.1f}%</tr>')
        f.write("""</table><h2>Previous pair → current pair → change</h2>
<p>Times mark the start of the current pair. Black means cosine 1.
Orange means cosine 0.5 or below. Each cell follows a fixed screen position.</p>""")
        for r in rows:
            f.write(f'<figure><figcaption>{html.escape(r["clip"])} · {int(r["second"])}s · '
                    f'{r["scene"]} · mean cosine {float(r["cos_mean"]):.3f} · '
                    f'95th percentile |Δ| {float(r["abs_p95"]):.4g}</figcaption>'
                    f'<img loading="lazy" src="{html.escape(r["image"])}"></figure>')


def encode(engine, path, start, end):
    from streamvl.session import VideoSession
    from streamvl.video import stream_pairs

    session = VideoSession(engine, fps=2, max_pairs=1)
    for index, frames in stream_pairs(path, start, end, fps=2):
        session.add_pair(index, frames)
        yield index, frames, session.pairs[index].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/redundancy"))
    p.add_argument("--manifest", type=Path, help="CSV with path,start,end,scene")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    out = args.out
    if args.report_only:
        return report(out)
    if args.manifest:
        with args.manifest.open() as f:
            clips = list(csv.DictReader(f))
    else:
        clips = [dict(path=str(video(v)), start=start, end=end, scene="unknown", video=v)
                 for v, start, end in [(207, 8, 20), (216, 30, 42), (204, 188, 200), (244, 0, 12)]]
    if not clips:
        p.error("empty manifest")
    for c in clips:
        if not Path(c["path"]).is_file():
            p.error(f'missing video {c["path"]}')
        c["start"], c["end"] = int(c["start"]), int(c["end"])
        if c["scene"] not in SCENES or c["start"] < 0 or c["end"] - c["start"] < 2:
            p.error(f"invalid clip {c}")
    from streamvl.engine import Engine, MODEL, REVISION

    out.mkdir(parents=True, exist_ok=False)
    (out / "run.json").write_text(json.dumps(dict(model=MODEL, revision=REVISION, fps=2,
                                                grid=GRID, clips=clips), indent=2))
    engine = Engine()
    rows = []
    for i, clip in enumerate(clips):
        start, end = clip["start"], clip["end"]
        samples = encode(engine, clip["path"], start, end)
        name = f'clip{i:02d}' + (f'-sb{clip["video"]}' if "video" in clip else "")
        rows.extend(study(samples, name, clip["scene"], start, end, out))
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report(out)


if __name__ == "__main__":
    main()
