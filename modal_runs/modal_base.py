"""What every Modal run shares: the image, the data volume and how scripts are started.

  modal run --detach modal_runs/modal_base.py::prepare

downloads the model, the questions and their videos to the volume. Run it once, before the others.
"""
import os
from pathlib import Path
import subprocess
import modal

app = modal.App("streamvl-prepare")
# The volume is named after the first run that used it.
volume = modal.Volume.from_name("streamvl-confirmation-v1", create_if_missing=True)
base = Path("/opt/streamvl")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("curl", "git", "libgomp1")
         .pip_install("uv")
         .workdir(str(base))
         .add_local_file("pyproject.toml", str(base / "pyproject.toml"), copy=True)
         .add_local_file("uv.lock", str(base / "uv.lock"), copy=True)
         .run_commands("uv sync --frozen --no-dev",
                       "ln -s /cache/data data")
         .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
         .add_local_dir("scripts", str(base / "scripts"), ignore=["**/__pycache__/**"])
         .add_local_dir("streamvl", str(base / "streamvl"), ignore=["**/__pycache__/**"]))
for filename in ("ovo_videos.json", "cached-2fps.jsonl"):
    image = image.add_local_file("evals/" + filename, str(base / "evals" / filename))


# Results go to each run's own volume. The model, questions and videos are read-only.
def shared(output, **resources):
    return dict(image=image.add_local_python_source("modal_base"), retries=0,
                single_use_containers=True, scaledown_window=2,
                volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output}, **resources)


def python(*args):
    subprocess.run([str(base / ".venv/bin/python"), *map(str, args)], cwd=base, check=True)


def run(output, *args):
    """Run a script and keep whatever it wrote, even if it fails."""
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        python(*args)
    finally:
        output.commit()


def report(results):
    """Print which parts of a parallel run failed."""
    for i, r in enumerate(results):
        print("PART", i, "failed: " + repr(r)[:300] if isinstance(r, Exception) else "ok", flush=True)
    print("ALL PARTS RETURNED", flush=True)


@app.function(image=image, volumes={"/cache": volume}, timeout=7200, cpu=4)
def prepare():
    Path("/cache/data").mkdir(exist_ok=True)  # what the data symlink points to
    for source in ("sb101", "ovo"):
        python("scripts/fetch_videos.py", source, "--workers", "4")
        volume.commit()
    python("-c", """from streamvl.engine import MODEL, REVISION
from huggingface_hub import snapshot_download
try:
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    import json
    from pathlib import Path
    root = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    index = root / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not all((root / name).is_file() for name in shards):
        raise FileNotFoundError("missing model weights")
    print("Cached processor and weights found")
except (OSError, ValueError):
    snapshot_download(MODEL, revision=REVISION)
from scripts.questions import questions, path
for s, n in [('sb101',198),('ovo',953)]:
    items = questions(s)
    assert len(items) == n and all(path(q).is_file() for q in items)
""")
    volume.commit()
