"""Ingestion and memory with fewer tokens per pair on an 18-minute stream, on one H100.

  modal run --detach modal_runs/modal_live_dropping.py::smoke --name <run>
  modal run --detach modal_runs/modal_live_dropping.py::full --name <run>
"""
import modal
from modal_base import run, shared

app = modal.App("streamvl-live-dropping")
output = modal.Volume.from_name("streamvl-live-dropping-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=4, memory=32768)


@app.function(timeout=600, max_containers=1, **gpu)
def smoke(name: str):
    run(output, "scripts/live_dropping.py", 60, 1, "/out/" + name)


@app.function(timeout=1500, max_containers=1, **gpu)
def full(name: str):
    run(output, "scripts/live_dropping.py", 1080, 2, "/out/" + name)
