"""Detached single-H100 profile. Evaluation inputs are read-only."""
import tempfile
from pathlib import Path
import modal
from modal_confirmation import image, run, volume

app = modal.App("streamvl-stage-profile")
image = image.add_local_python_source("modal_confirmation")


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, timeout=870,
              max_containers=1, scaledown_window=2, retries=0,
              volumes={"/cache": volume.with_mount_options(read_only=True)})
def profile():
    import os
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/profile-triton")
    with tempfile.TemporaryDirectory() as tmp:
        run("scripts/profile_eval.py", tmp)
        return (Path(tmp) / "profile.json").read_text()
