"""Fewer frames, smaller frames or fewer tokens per frame, and a GPU profile, on H100s.

  modal run --detach modal_runs/modal_sampling.py::smoke --job accuracy --name <run>
  modal run --detach modal_runs/modal_sampling.py::full --name <run>
  modal run --detach modal_runs/modal_sampling.py::profile --name <run>
"""
import modal
from modal_base import report, run, shared

app = modal.App("streamvl-sampling")
output = modal.Volume.from_name("streamvl-sampling-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=4, memory=49152)


@app.function(timeout=600, max_containers=2, **gpu)
def smoke(job: str, name: str):
    run(output, "scripts/sampling.py", job, name, *(() if job == "profile" else (0, 2)), "smoke")


@app.function(timeout=1800, max_containers=8, **gpu)
def accuracy(index: int, workers: int, name: str):
    run(output, "scripts/sampling.py", "accuracy", name, index, workers)


@app.function(timeout=600, max_containers=1, **gpu)
def profile(name: str):
    run(output, "scripts/sampling.py", "profile", name)


@app.function(timeout=3600, **shared(output, cpu=.25, memory=512))
def full(name: str, workers: int = 8):
    report(accuracy.starmap([(i, workers, name) for i in range(workers)], return_exceptions=True))
