"""Run any experiment on H100s with Modal.

  modal run --detach experiments/modal_app.py::prepare                     the model, 1,151 questions and videos
  modal run --detach experiments/modal_app.py::prepare --source lvbench    or sb201, or heldout
  modal run --detach experiments/modal_app.py::gpu --args "latency curve v1 smoke"
  modal run --detach experiments/modal_app.py::shards --count 8 --args "accuracy run v1 keep220,keep124 sb101,ovo"
  modal run --detach experiments/modal_app.py::gpu --args "streams run s1 smoke"
  modal volume get streamvl out/v1

`gpu` runs one script on one H100. `shards` splits its videos over several, passing each its part. Finished
videos are skipped, so a run can be started again.
"""
import os
import shlex
import subprocess
from pathlib import Path

import modal

app = modal.App("streamvl")
volume = modal.Volume.from_name("streamvl", create_if_missing=True)
BASE = Path("/opt/streamvl")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("curl", "git", "libgomp1")
         .pip_install("uv")
         .workdir(str(BASE))
         .add_local_file("pyproject.toml", str(BASE / "pyproject.toml"), copy=True)
         .add_local_file("uv.lock", str(BASE / "uv.lock"), copy=True)
         .run_commands("uv sync --frozen --no-dev", "ln -s /volume/data data")
         .run_commands("uv pip install --python .venv/bin/python --no-deps flash-attn-3==3.0.1 --index-url https://download.pytorch.org/whl/cu128",
                       "uv pip install --python .venv/bin/python einops")  # FlashAttention 3, for the second post
         .env({"HF_HOME": "/volume/hf", "STREAMVL_OUT": "/volume/out", "PYTHONUNBUFFERED": "1",
               "TRITON_CACHE_DIR": "/tmp/triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "CUDA_HOME": "/usr/local/cuda"})  # it need not exist, but PyTorch won't compile kernels.cu without the name
         .add_local_dir("streamvl", str(BASE / "streamvl"), ignore=["**/__pycache__/**"])
         .add_local_dir("experiments", str(BASE / "experiments"), ignore=["**/__pycache__/**"]))
SECOND_POST = ("streams", "streams_accuracy")  # measured with PyTorch's default allocator
shared = dict(image=image, volumes={"/volume": volume}, retries=0)


def python(*args):
    volume.reload()  # a reused container may not have seen the latest files
    try:
        subprocess.run([str(BASE / ".venv/bin/python"), *map(str, args)], cwd=BASE, check=True)
    finally:
        volume.commit()  # keep whatever it wrote, even if it fails


@app.function(cpu=2, memory=4096, timeout=7200, max_containers=14, **shared)
def cpu(args: str):
    Path("/volume/data").mkdir(exist_ok=True)  # what the data symlink points to
    script, *rest = shlex.split(args)
    python(f"experiments/{script}.py", *rest)


@app.function(cpu=2, memory=16384, timeout=7200, **shared)
def model():
    python("-c", "from streamvl.engine import MODEL, REVISION; from huggingface_hub import snapshot_download; "
                 "snapshot_download(MODEL, revision=REVISION)")


@app.function(cpu=.25, memory=512, timeout=14400, **shared)
def prepare(source: str = ""):
    if source == "lvbench":
        list(cpu.map([f"lvbench fetch {chunk}" for chunk in range(1, 15)]))
        cpu.remote("lvbench select")
    elif source:
        cpu.remote(f"data {source}")
    else:
        model.remote()
        for name in ("sb101", "ovo"):  # in turn, because both write the question files
            cpu.remote(f"data {name}")


@app.function(gpu="H100!", cpu=12, memory=65536, timeout=14400, single_use_containers=True, scaledown_window=2,
              max_containers=8, **shared)
def gpu(args: str):
    os.environ["HF_HUB_OFFLINE"] = "1"
    script, *rest = shlex.split(args)
    if script in SECOND_POST:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    python(f"experiments/{script}.py", *rest)


@app.function(cpu=.25, memory=512, timeout=15000, **shared)
def shards(args: str, count: int = 8):
    for i, r in enumerate(gpu.map([f"{args} {i} {count}" for i in range(count)], return_exceptions=True)):
        print("PART", i, f"failed: {r!r}"[:300] if isinstance(r, Exception) else "ok", flush=True)
