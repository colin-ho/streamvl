"""LVBench with 60 frame pairs instead of the full history, on H100s.

  modal run --detach modal_runs/modal_sparse.py::smoke --name <run>
  modal run --detach modal_runs/modal_sparse.py::full --name <run>

Uses the videos and questions that modal_lvbench.py puts on its volume.
"""
import modal
from modal_base import report, run, shared

app = modal.App("streamvl-sparse")
output = modal.Volume.from_name("streamvl-lvbench-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=12, memory=65536)


@app.function(timeout=1500, max_containers=1, **gpu)
def smoke(name: str):
    run(output, "scripts/sparse.py", name, 0, 1, "smoke")


@app.function(timeout=3600, max_containers=4, **gpu)
def sparse(index: int, workers: int, name: str):
    run(output, "scripts/sparse.py", name, index, workers)


@app.function(timeout=6000, **shared(output, cpu=.25, memory=512))
def full(name: str, workers: int = 4):
    report(sparse.starmap([(i, workers, name) for i in range(workers)], return_exceptions=True))
