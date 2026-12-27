"""Recall of old events and live timing on H100s, detached. Inputs are read-only."""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-recall")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-recall-v1", create_if_missing=True)
common = dict(image=image, retries=0, single_use_containers=True, scaledown_window=2,
              volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})
gpu = dict(gpu="H100!", cpu=4, memory=49152, **common)


def run(*args):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/recall.py", *map(str, args)],
                       cwd=base, check=True)
    finally:
        output.commit()


@app.function(timeout=900, max_containers=3, **gpu)
def smoke(job, name):
    run(job, name, *((0, 6, "smoke") if job == "recall" else ("smoke",) if job == "timing" else ()))


@app.function(timeout=2700, max_containers=6, **gpu)
def recall(index, workers, name):
    run("recall", name, index, workers)


@app.function(timeout=1200, max_containers=1, **gpu)
def timing(name):
    run("timing", name)


@app.function(timeout=600, max_containers=1, cpu=4, memory=8192, **common)
def look(name):
    run("look", name)
