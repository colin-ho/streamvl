"""LVBench questions asked right away and 25 minutes later, on H100s. Videos stay on their own Modal volume.

  modal run --detach modal_runs/modal_lvbench.py::prepare
  modal run --detach modal_runs/modal_lvbench.py::smoke --job recall --name <run>
  modal run --detach modal_runs/modal_lvbench.py::smoke --job blind --name <run>
  modal run --detach modal_runs/modal_lvbench.py::full --name <run>

blind is a full pass without video, which the report needs.

LVBench is CC BY-NC-SA 4.0 (no commercial use). The mirror is pinned to one revision.
"""
import subprocess
import modal
from modal_base import report, run, shared

app = modal.App("streamvl-lvbench")
output = modal.Volume.from_name("streamvl-lvbench-v1", create_if_missing=True)
MIRROR = "https://huggingface.co/datasets/lmms-eval/LVBench/resolve/a2ee023e44e4bc39c5f66442d63fee365370b4de/video_chunks/"
QUESTIONS = "https://huggingface.co/datasets/zai-org/LVBench/resolve/0caedb92002cc268bad486449e551c76f0485670/video_info.meta.jsonl"
DIGEST = "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f"
common = shared(output)
gpu = shared(output, gpu="H100!", cpu=12, memory=65536)


@app.function(timeout=3600, max_containers=14, cpu=2, memory=4096, **common)
def fetch(n):
    """Copy the mp4s of one archive to the volume, named by video id only."""
    import re
    import shutil
    import zipfile
    from pathlib import Path
    folder, archive = Path("/out/videos"), Path(f"/tmp/{n}.zip")
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", MIRROR + f"videos_chunk_{n:03d}.zip",
                    "-o", str(archive)], check=True)
    got = []
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            name = Path(m.filename)
            if m.is_dir() or name.suffix != ".mp4" or not re.fullmatch(r"[\w-]{11}", name.stem):
                print("SKIPPED", n, m.filename[:80], flush=True)
                continue
            target = folder / f"{name.stem}.mp4"
            if not target.exists() or target.stat().st_size != m.file_size:
                part = target.with_suffix(".part")
                with z.open(m) as a, part.open("wb") as b:
                    shutil.copyfileobj(a, b, 1 << 22)
                part.replace(target)
            got.append(name.stem)
    output.commit()
    print("FETCHED", n, len(got), "videos", flush=True)
    return got


@app.function(timeout=1800, cpu=2, memory=4096, **common)
def select():
    import hashlib
    from pathlib import Path
    file = Path("/out/lv.jsonl")
    subprocess.run(["curl", "-fsSL", "--retry", "5", QUESTIONS, "-o", str(file)], check=True)
    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("LVBench's questions changed")
    run(output, "scripts/lvbench.py", "select")


@app.function(timeout=3600, cpu=.25, memory=512, **common)
def prepare():
    got = [v for part in fetch.map(range(1, 15)) for v in part]
    print("ALL FETCHED", len(got), len(set(got)), flush=True)
    select.remote()


@app.function(timeout=2400, max_containers=2, **gpu)
def smoke(job: str, name: str):
    run(output, "scripts/lvbench.py", job, name, *((0, 1, "smoke") if job == "recall" else ()))


@app.function(timeout=7200, max_containers=8, **gpu)
def recall(index: int, workers: int, name: str):
    run(output, "scripts/lvbench.py", "recall", name, index, workers)


@app.function(timeout=9000, cpu=.25, memory=512, **common)
def full(name: str, workers: int = 8):
    report(recall.starmap([(i, workers, name) for i in range(workers)], return_exceptions=True))
