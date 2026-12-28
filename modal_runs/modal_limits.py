"""Baseline accuracy, held-out videos and streams per GPU, on H100s.

  modal run --detach modal_runs/modal_limits.py::fetch
  modal run --detach modal_runs/modal_limits.py::smoke --job baseline --name <run>
  modal run --detach modal_runs/modal_limits.py::full --job baseline --name <run>
  modal run --detach modal_runs/modal_limits.py::streams --name <run>

fetch downloads the held-out videos, which heldout and nothing else needs.
"""
import modal
from modal_base import report, run, shared

app = modal.App("streamvl-limits")
output = modal.Volume.from_name("streamvl-limits-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=4, memory=49152)
WORKERS = {"baseline": 6, "heldout": 2}


@app.function(timeout=2400, **shared(output, cpu=2, memory=4096))
def fetch():
    run(output, "scripts/limits.py", "fetch", "-")


@app.function(timeout=600, max_containers=3, **gpu)
def smoke(job: str, name: str):
    run(output, "scripts/limits.py", job, name, *(() if job == "streams" else (0, 2)), "smoke")


@app.function(timeout=1500, max_containers=6, **gpu)
def part(job: str, index: int, name: str):
    run(output, "scripts/limits.py", job, name, index, WORKERS[job])


@app.function(timeout=3600, **shared(output, cpu=.25, memory=512))
def full(job: str, name: str):
    report(part.starmap([(job, i, name) for i in range(WORKERS[job])], return_exceptions=True))


@app.function(timeout=1500, max_containers=1, **gpu)
def streams(name: str):
    run(output, "scripts/limits.py", "streams", name)
