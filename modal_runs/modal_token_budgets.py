"""Every token budget on the 1,151 questions, split over four H100s.

  modal run --detach modal_runs/modal_token_budgets.py::smoke --name <run>
  modal run --detach modal_runs/modal_token_budgets.py::full --name <run>
"""
import modal
from modal_base import report, run, shared

app = modal.App("streamvl-token-budgets")
output = modal.Volume.from_name("streamvl-token-budgets-v1", create_if_missing=True)
gpu = shared(output, gpu="H100!", cpu=4, memory=32768)


@app.function(timeout=900, max_containers=1, **gpu)
def smoke(name: str, arms: str = "all"):
    run(output, "scripts/token_budgets.py", name, 0, arms, "smoke")


@app.function(timeout=14400, max_containers=4, **gpu)
def worker(index: int, name: str, arms: str):
    run(output, "scripts/token_budgets.py", name, index, arms)


@app.function(timeout=15000, **shared(output, cpu=.25, memory=512))
def full(name: str, arms: str = "all"):
    report(worker.starmap([(i, name, arms) for i in range(4)], return_exceptions=True))
