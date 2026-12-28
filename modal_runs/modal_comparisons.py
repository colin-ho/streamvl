"""Sparse-history and decoded-frame comparisons on H100s, detached. Inputs are read-only."""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-comparisons")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-lvbench-v1")
common = dict(image=image, retries=0, single_use_containers=True, scaledown_window=2,
              volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})
gpu = dict(gpu="H100!", cpu=12, memory=65536, **common)


def run(*args):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/comparisons.py", *map(str, args)],
                       cwd=base, check=True)
    finally:
        output.commit()


@app.function(timeout=1500, max_containers=1, **gpu)
def latency(name):
    run("latency", name)


@app.function(timeout=1500, max_containers=1, **gpu)
def smoke(name):
    run("sparse", name, 0, 1, "smoke")


@app.function(timeout=3600, max_containers=4, **gpu)
def sparse(index, workers, name):
    run("sparse", name, index, workers)


@app.function(timeout=6000, cpu=.25, memory=512, **common)
def full(name, workers=4):
    for i, r in enumerate(sparse.starmap([(i, workers, name) for i in range(workers)], return_exceptions=True)):
        print("SHARD", i, "failed: " + repr(r)[:300] if isinstance(r, Exception) else "ok", flush=True)
    print("ALL SHARDS RETURNED", flush=True)
