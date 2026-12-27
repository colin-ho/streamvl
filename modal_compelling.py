"""Token budget choices, long histories and a profile on H100s, detached.

Evaluation inputs are read-only. Results go to their own volume.
"""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-compelling")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-compelling-v1", create_if_missing=True)
gpu = dict(image=image, gpu="H100!", cpu=4, memory=49152, retries=0, single_use_containers=True,
           scaledown_window=2,
           volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})


def run(*args):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/compelling.py", *map(str, args)],
                       cwd=base, check=True)
    finally:
        output.commit()


@app.function(timeout=600, max_containers=3, **gpu)
def smoke(job, name):
    run(job, name, *(() if job == "profile" else (0, 2)), "smoke")


@app.function(timeout=1800, max_containers=8, **gpu)
def accuracy(index, workers, name):
    run("accuracy", name, index, workers)


@app.function(timeout=2100, max_containers=2, **gpu)
def history(index, workers, name):
    run("history", name, index, workers)


@app.function(timeout=600, max_containers=1, **gpu)
def profile(name):
    run("profile", name)
