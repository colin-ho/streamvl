"""Run from repo root with modal run --env dev-colin modal_confirmation.py."""
import os
from pathlib import Path
import subprocess
import modal

app = modal.App("streamvl-confirmation")
volume = modal.Volume.from_name("streamvl-confirmation-v1", create_if_missing=True)
store = Path("/cache")
base = Path("/opt/streamvl")
sources = ("sb101", "ovo")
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
for filename in ("ovo_videos.json", "refresh-ovo.jsonl", "refresh-sb101.jsonl"):
    image = image.add_local_file("evals/" + filename, str(base / "evals" / filename))


def run(*args):
    subprocess.run([str(base / ".venv/bin/python"), *args], cwd=base, check=True)


@app.function(image=image, volumes={"/cache": volume}, timeout=7200, cpu=4)
def prepare():
    urls = {
        "sb/questions.csv": "https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/StreamingBench/Real_Time_Visual_Understanding.csv",
        "ovo/ovo_bench_new.json": "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json",
    }
    for name, url in urls.items():
        path = store / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", path], check=True)
    for source in sources:
        run("scripts/fetch_videos.py", source, "--workers", "4")
        volume.commit()
    run("-c", """from streamvl.engine import MODEL, REVISION
from huggingface_hub import snapshot_download
snapshot_download(MODEL, revision=REVISION)
from scripts.questions import questions, path
for s, n in [('sb101',198),('ovo',953)]:
    items = questions(s)
    assert len(items) == n and all(path(q).is_file() for q in items)
""")
    volume.commit()


@app.function(image=image, volumes={"/cache": volume}, gpu="H100!", cpu=4,
              memory=32768, timeout=21600, max_containers=1, scaledown_window=2)
def evaluate(commit: str, full: bool):
    volume.reload()
    run("-c", "import torch; print(torch.cuda.get_device_name(), torch.__version__)")
    out = store / "results" / commit
    out.mkdir(parents=True, exist_ok=True)
    refs = [base / f"evals/refresh-{s}.jsonl" for s in sources]
    files = [out / f"{s}.jsonl" for s in sources]
    script = "scripts/token_reuse.py"
    # Supply the local source revision without uploading the private Git history.
    os.environ["STREAMVL_COMMIT"] = commit
    try:
        for s, ref in zip(sources, refs):
            sample = out / f"check-{s}.jsonl"
            run(script, s, "--policies", "off", "--limit", "2", "--out", sample)
            volume.commit()
            run(script, "--validate", ref, "--out", sample)
        if full:
            for s, file in zip(sources, files):
                run(script, s, "--policies", "confirm", "--out", file)
                volume.commit()
            run("scripts/token_reuse_confirm.py", *files, "--baseline", *refs, "--out", out)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(full: bool = False):
    if os.environ.get("MODAL_PROFILE") != "eventual" or os.environ.get("MODAL_ENVIRONMENT") != "dev-colin":
        raise RuntimeError("Set MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise RuntimeError("Commit source changes before starting a run")
    prepare.remote()
    evaluate.remote(commit, full)
