"""Measure the hardware ceilings that bound inference. Needs PyTorch with CUDA.

Synthetic tensors only: no model or video is loaded. Medians are printed and
every sample is written to results/.
"""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

DEV = "cuda"
DTYPE = torch.bfloat16
GIB = 1024**3


def gpu_ms(fn, reps, warmup=3):
    """Per-call GPU time from CUDA events, in milliseconds."""
    for _ in range(warmup):
        fn()
    pairs = []
    for _ in range(reps):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in pairs]


def timing_trap(reps):
    """Time the same matmul with and without waiting for the GPU."""
    a = torch.randn(8192, 8192, device=DEV, dtype=DTYPE)
    out = torch.empty_like(a)
    for _ in range(3):
        torch.mm(a, a, out=out)
    no_wait, waited = [], []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.mm(a, a, out=out)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        no_wait.append((t1 - t0) * 1e3)
        waited.append((t2 - t0) * 1e3)
    return {"no_wait_ms": no_wait, "waited_ms": waited}


def compute(reps):
    """Large dense matmul: every weight is reused thousands of times."""
    n = 16384
    a = torch.randn(n, n, device=DEV, dtype=DTYPE)
    out = torch.empty_like(a)
    ms = gpu_ms(lambda: torch.mm(a, a, out=out), reps)
    return {"n": n, "ms": ms, "tflops": [2 * n**3 / (t * 1e9) for t in ms]}


def vram(reps):
    """Copy within VRAM. A copy reads and writes, so it moves 2x its size."""
    size = 4 * GIB
    src = torch.ones(size, device=DEV, dtype=torch.uint8)
    dst = torch.empty_like(src)
    ms = gpu_ms(lambda: dst.copy_(src), reps)
    return {"bytes_moved": 2 * size, "ms": ms,
            "gb_s": [2 * size / (t * 1e6) for t in ms]}


def host_to_gpu(reps):
    size = GIB
    dst = torch.empty(size, device=DEV, dtype=torch.uint8)
    result = {}
    for name, pin in (("pageable", False), ("pinned", True)):
        src = torch.ones(size, dtype=torch.uint8, pin_memory=pin)
        dst.copy_(src)
        samples = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dst.copy_(src)
            torch.cuda.synchronize()
            samples.append(size / (time.perf_counter() - t0) / 1e9)
        result[name + "_gb_s"] = samples
    return result


def dispatch(reps):
    """Cost of launching a near-empty kernel, queued versus waited on."""
    x = torch.ones(1, device=DEV)
    count = 1000
    queued, waited = [], []
    for _ in range(reps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(count):
            x.add_(1)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(count):
            x.add_(1)
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        queued.append((t1 - t0) / count * 1e6)
        waited.append((t2 - t1) / count * 1e6)
    return {"queued_us": queued[1:], "waited_us": waited[1:]}


def batch_sweep(reps):
    """Push B token vectors through 4 GiB of weights.

    The stack is far larger than the GPU's cache, so each pass must stream all
    the weights from VRAM. B=1 resembles decode; large B resembles prefill.
    """
    n, layers = 8192, 32
    weights = [torch.randn(n, n, device=DEV, dtype=DTYPE) for _ in range(layers)]
    weight_bytes = layers * n * n * 2
    rows = []
    for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        x = torch.randn(batch, n, device=DEV, dtype=DTYPE)
        out = torch.empty_like(x)

        def run():
            for w in weights:
                torch.mm(x, w, out=out)

        ms = gpu_ms(run, reps)
        mid = statistics.median(ms)
        rows.append({"batch": batch, "ms": ms, "median_ms": mid,
                     "tflops": 2 * batch * layers * n * n / (mid * 1e9),
                     "weight_gb_s": weight_bytes / (mid * 1e6)})
    return {"weight_bytes": weight_bytes, "rows": rows}


def smi():
    fields = ("driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,"
              "pcie.link.gen.current,pcie.link.width.current,memory.used")
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + fields,
                          "--format=csv,noheader"], capture_output=True, text=True)
    return dict(zip(fields.split(","), out.stdout.strip().split(", ")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent.parent / "results")
    args = parser.parse_args()

    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "cuda": torch.version.cuda, "reps": args.reps, "smi_before": smi()}
    for bench in (timing_trap, compute, vram, host_to_gpu, dispatch, batch_sweep):
        report[bench.__name__] = bench(args.reps)
        report[bench.__name__]["smi_after"] = smi()
        torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"microbench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2))

    def show(label, samples, unit):
        print(f"{label:<28}{statistics.median(samples):>10.2f} {unit:<8}"
              f"(min {min(samples):.2f}, max {max(samples):.2f})")

    print(f"{report['gpu']}, torch {report['torch']}, {args.reps} reps, medians\n")
    show("matmul timed, no wait", report["timing_trap"]["no_wait_ms"], "ms")
    show("matmul timed, waited", report["timing_trap"]["waited_ms"], "ms")
    show("bf16 matmul", report["compute"]["tflops"], "TFLOP/s")
    show("VRAM copy (read+write)", report["vram"]["gb_s"], "GB/s")
    show("host to GPU, pageable", report["host_to_gpu"]["pageable_gb_s"], "GB/s")
    show("host to GPU, pinned", report["host_to_gpu"]["pinned_gb_s"], "GB/s")
    show("tiny kernel, queued", report["dispatch"]["queued_us"], "us")
    show("tiny kernel, waited", report["dispatch"]["waited_us"], "us")
    print(f"\n{'batch':>6}{'ms/pass':>10}{'ms/token':>10}{'TFLOP/s':>10}{'weights GB/s':>14}")
    for r in report["batch_sweep"]["rows"]:
        print(f"{r['batch']:>6}{r['median_ms']:>10.3f}{r['median_ms'] / r['batch']:>10.4f}"
              f"{r['tflops']:>10.2f}{r['weight_gb_s']:>14.0f}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
