"""The timing runs in scripts/latency.py and scripts/realtime.py, each on one H100.

  modal run --detach modal_runs/modal_latency.py::measure --job curve --name <run>
  modal run --detach modal_runs/modal_latency.py::realtime --name <run> --cap 64
"""
import modal
from modal_base import run, shared

app = modal.App("streamvl-latency")
output = modal.Volume.from_name("streamvl-latency-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=12, memory=65536)


@app.function(timeout=2400, max_containers=1, **gpu)
def measure(job: str, name: str):
    run(output, "scripts/latency.py", job, name)


@app.function(timeout=1200, max_containers=1, **gpu)
def realtime(name: str, cap: int = 64):
    run(output, "scripts/realtime.py", "data/ovo/videos/AutoEvalMetaData/44.mp4", "--history", 600,
        "--seconds", 45, "--cap", cap, "--flash-only", "--out", f"/out/{name}/realtime-{cap}.json")
