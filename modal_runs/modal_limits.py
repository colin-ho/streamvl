"""Baseline accuracy, held-out videos and concurrent streams on H100s, detached.

Evaluation inputs are read-only. Held-out videos and results go to their own volume.
"""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-limits")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-limits-v1", create_if_missing=True)
shared = dict(image=image, retries=0, single_use_containers=True, scaledown_window=2,
              volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})
gpu = dict(gpu="H100!", cpu=4, memory=49152, **shared)


def run(*args):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/limits.py", *map(str, args)],
                       cwd=base, check=True)
    finally:
        output.commit()


@app.function(cpu=2, memory=4096, timeout=2400, **shared)
def fetch():
    run("fetch", "-")


@app.function(timeout=600, max_containers=3, **gpu)
def smoke(job, name):
    run(job, name, *(() if job == "streams" else (0, 2)), "smoke")


@app.function(timeout=1320, max_containers=6, **gpu)
def baseline(index, workers, name):
    run("baseline", name, index, workers)


@app.function(timeout=1500, max_containers=2, **gpu)
def heldout(index, workers, name):
    run("heldout", name, index, workers)


@app.function(timeout=1500, max_containers=1, **gpu)
def streams(name):
    run("streams", name)
