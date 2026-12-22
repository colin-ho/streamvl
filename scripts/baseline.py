"""Time the baseline engine on one video window and one question."""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import transformers
from torch.profiler import ProfilerActivity, profile

from streamvl.engine import MODEL, REVISION, Engine
from streamvl.video import load_window


def percentile(samples, q):
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def kernel_stats(fn):
    """Kernels launched by fn, their summed GPU time, and median unprofiled wall time."""
    walls = []
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1e3)
    wall = statistics.median(walls)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
        result = fn()
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type.name == "CUDA"
               and not e.name.startswith(("Memcpy", "Memset", "Activity Buffer"))]
    top = {}
    for e in kernels:
        top[e.name[:70]] = top.get(e.name[:70], 0) + e.device_time_total / 1e3
    return result, {"kernels": len(kernels), "wall_ms": wall,
                    "gpu_busy_ms": sum(e.device_time_total for e in kernels) / 1e3,
                    "top_ms": dict(sorted(top.items(), key=lambda kv: -kv[1])[:6])}


def layer_times(engine, fn):
    """GPU time inside each kind of language-model layer, from CUDA events."""
    spans, handles = {}, []

    def hook(kind):
        def record(*_):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            spans.setdefault(kind, []).append(event)
        return record

    for layer in engine.model.model.language_model.layers:
        for name in ("linear_attn", "self_attn", "mlp"):
            if module := getattr(layer, name, None):
                handles += [module.register_forward_pre_hook(hook(name)),
                            module.register_forward_hook(hook(name))]
    try:
        fn()
        torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()
    return {k: sum(a.elapsed_time(b) for a, b in zip(e[::2], e[1::2]))
            for k, e in spans.items()}


@torch.inference_mode()
def profile_stages(engine, args):
    frames, indices, _ = load_window(args.video, args.start, args.end, args.fps)
    inputs = engine.preprocess(frames, indices, args.fps, args.question).to("cuda")
    vision, v = kernel_stats(lambda: engine.encode_vision(inputs))
    (cache, token), p = kernel_stats(lambda: engine.prefill(inputs, vision))
    _, s = kernel_stats(lambda: engine.step(token, cache))
    p["layers_ms"] = layer_times(engine, lambda: engine.prefill(inputs, vision))
    s["layers_ms"] = layer_times(engine, lambda: engine.step(token, cache))
    return {"vision": v, "prefill": p, "decode_step": s}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("question")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=10)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--linear-attention", choices=["fla", "reference"], default="fla")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    def ask():
        return engine.answer(args.video, args.question, args.start, args.end,
                             args.fps, args.max_new_tokens)

    t0 = time.perf_counter()
    engine = Engine(linear_attention=args.linear_attention)
    load_s = time.perf_counter() - t0
    warmup_ms = [ask().ttft_ms for _ in range(3)]
    torch.cuda.reset_peak_memory_stats()
    runs = [ask() for _ in range(args.reps)]
    peak = {"allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
    kernels = profile_stages(engine, args)

    def sh(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()

    report = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": sh("git", "rev-parse", "HEAD"), "dirty": bool(sh("git", "status", "--porcelain")),
        "model": MODEL, "revision": REVISION, "dtype": "bfloat16", "attention": "sdpa",
        "gpu": torch.cuda.get_device_name(),
        "driver": sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "triton": version("triton"),
        "fla": version("flash-linear-attention"),
        "video_sha256": hashlib.sha256(args.video.read_bytes()).hexdigest(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "load_s": load_s, "warmup_ttft_ms": warmup_ms, "peak": peak,
        "counts": runs[0].counts, "answer": runs[0].text,
        "deterministic": all(r.token_ids == runs[0].token_ids for r in runs),
        "kernels": kernels,
        "runs": [{"ttft_ms": r.ttft_ms, "stages_ms": r.stages_ms, "step_ms": r.step_ms}
                 for r in runs]}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"baseline-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))

    print(f"Q: {args.question}\nA: {report['answer']}\n   {report['counts']}")
    print(f"   same tokens every run: {report['deterministic']}\n")
    print(f"load {load_s:.1f}s, first query {warmup_ms[0]:.0f} ms, peak {peak}\n")
    print(f"{'stage (n=' + str(len(runs)) + ')':<20}{'p50 ms':>9}{'p95 ms':>9}")
    rows = {k: [r.stages_ms[k] for r in runs] for k in runs[0].stages_ms}
    rows["TTFT end to end"] = [r.ttft_ms for r in runs]
    rows["per new token"] = [s for r in runs for s in r.step_ms]
    for name, samples in rows.items():
        if samples:
            print(f"{name:<20}{statistics.median(samples):>9.2f}{percentile(samples, .95):>9.2f}")
    print(f"\n{'one pass':<14}{'kernels':>9}{'wall ms':>10}{'GPU busy ms':>13}{'busy':>7}")
    for name, k in kernels.items():
        print(f"{name:<14}{k['kernels']:>9}{k['wall_ms']:>10.2f}{k['gpu_busy_ms']:>13.2f}"
              f"{k['gpu_busy_ms'] / k['wall_ms']:>7.0%}")
    for name in ("prefill", "decode_step"):
        parts = ", ".join(f"{k} {v:.2f}" for k, v in kernels[name]["layers_ms"].items())
        print(f"{name} ms by layer type: {parts}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
