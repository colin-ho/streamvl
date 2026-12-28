"""One H100, detached. Evaluation inputs are read-only, results go to their own volume."""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-live-omission")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-live-omission-v1", create_if_missing=True)
gpu = dict(image=image, gpu="H100!", cpu=4, memory=32768, max_containers=1,
           scaledown_window=2, retries=0, single_use_containers=True,
           volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})


def measure(seconds, repeats, name):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/live-triton")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/live_omission.py",
                        str(seconds), str(repeats), "/out/" + name], cwd=base, check=True)
    finally:
        output.commit()


@app.function(timeout=600, **gpu)
def smoke(name):
    measure(60, 1, name)


@app.function(timeout=1500, **gpu)
def full(name):
    measure(1080, 2, name)
