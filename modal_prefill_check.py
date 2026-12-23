"""Detached A/B test against the original 2 fps evaluation on cached videos."""
import modal
from modal_confirmation import base, image, run, volume

image = image.add_local_python_source("modal_confirmation")

app = modal.App("streamvl-prefill-check")


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, timeout=870,
              max_containers=1, scaledown_window=2,
              volumes={"/cache": volume.with_mount_options(read_only=True)})
def check():
    import os
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/prefill-triton")
    run(str(base / "scripts/prefill_check.py"))
