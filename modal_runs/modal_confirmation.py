"""Use modal_runs/launch_confirmation.sh to submit the entire pipeline in detached mode."""
import hashlib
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
for filename in ("ovo_videos.json",):
    image = image.add_local_file("evals/" + filename, str(base / "evals" / filename))


def run(*args):
    subprocess.run([str(base / ".venv/bin/python"), *args], cwd=base, check=True)


@app.function(image=image, volumes={"/cache": volume}, timeout=7200, cpu=4)
def prepare():
    urls = {
        "sb/questions.csv": "https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/StreamingBench/Real_Time_Visual_Understanding.csv",
        "ovo/ovo_bench_new.json": "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json",
    }
    import sys
    sys.path.insert(0, str(base))
    from scripts.questions import OVO_DIGEST, questions, path as video_path
    from scripts.streamingbench import DIGEST
    hashes = {"sb/questions.csv": DIGEST, "ovo/ovo_bench_new.json": OVO_DIGEST}
    for name, url in urls.items():
        path = store / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]:
            continue
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--max-time", "120", "--retry", "3", url, "-o", tmp], check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Unexpected annotation digest for {name}")
        tmp.replace(path)
    for source in sources:
        # fetch_videos publishes each file atomically after checking its size.
        paths = {video_path(q) for q in questions(source)}
        missing = sum(not p.is_file() or not p.stat().st_size for p in paths)
        print(f"{source}: {len(paths) - missing}/{len(paths)} videos cached", flush=True)
        if missing:
            run("scripts/fetch_videos.py", source, "--workers", "4")
        volume.commit()
    run("-c", """from streamvl.engine import MODEL, REVISION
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


@app.function(image=image, volumes={"/cache": volume}, gpu="H100!", cpu=4,
              memory=32768, timeout=21600, max_containers=1, single_use_containers=True)
def evaluate(commit: str, full: bool):
    # Fresh mount per call. Never reload a volume with open video handles.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRITON_CACHE_DIR"] = str(store / "triton-h100")
    run("-c", "import torch; print(torch.cuda.get_device_name(), torch.__version__)")
    out = store / "results" / commit
    out.mkdir(parents=True, exist_ok=True)
    refs = [out / f"baseline-{s}.jsonl" for s in sources]
    files = [out / f"{s}.jsonl" for s in sources]
    script = "scripts/token_reuse.py"
    # Supply the local source revision without uploading the private Git history.
    os.environ["STREAMVL_COMMIT"] = commit
    try:
        for s, ref in zip(sources, refs):
            print(f"Checking H100 baseline parity on {s}", flush=True)
            sample = out / f"check-{s}.jsonl"
            run("scripts/refresh_eval.py", s, "--mc-only", "--limit", "2",
                "--out", out / f"reference-check-{s}.jsonl")
            run(script, s, "--policies", "off", "--limit", "2", "--out", sample)
            volume.commit()
            run(script, "--validate", out / f"reference-check-{s}.jsonl", "--out", sample)
        if full:
            for s, ref in zip(sources, refs):
                print(f"Recording H100 baseline for {s}", flush=True)
                run("scripts/refresh_eval.py", s, "--mc-only", "--out", ref)
                volume.commit()
            for s, file in zip(sources, files):
                run("scripts/check_resume.py", out, commit, s)
                volume.commit()
                print(f"Running confirmation on {s}", flush=True)
                # The evaluator prints progress after closing each complete video.
                with subprocess.Popen([str(base / ".venv/bin/python"), script, s,
                                       "--policies", "confirm", "--out", str(file)],
                                      cwd=base, stdout=subprocess.PIPE, text=True) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        if " min " in line:
                            volume.commit()
                    if proc.wait():
                        raise subprocess.CalledProcessError(proc.returncode, proc.args)
                run("scripts/check_resume.py", out, commit, s)
                volume.commit()
            run("scripts/token_reuse_confirm.py", *files, "--baseline", *refs, "--out", out)
    finally:
        volume.commit()


@app.function(image=image, timeout=30600, nonpreemptible=True, cpu=0.125, memory=512, scaledown_window=2)
def pipeline(commit: str, full: bool):
    # The CLI waits on a single remote call. Both child calls are made on Modal.
    print(f"Preparing {commit}", flush=True)
    prepare.remote()
    print("CPU staging complete. Starting baseline validation.", flush=True)
    evaluate.remote(commit, full)
    print(f"Finished. Results in /results/{commit}", flush=True)


@app.local_entrypoint()
def main(full: bool = False, resume: str = ""):
    if not (os.environ.get("MODAL_PROFILE") and os.environ.get("MODAL_ENVIRONMENT")):
        raise RuntimeError("Set MODAL_PROFILE and MODAL_ENVIRONMENT, so this can't launch in the wrong workspace")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise RuntimeError("Commit source changes before starting a run")
    if resume:
        # Permit launcher-only changes. Use exactly the original evaluator and inputs.
        old = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                       resume + "^{commit}"], text=True).strip()
        subprocess.run(["git", "diff", "--exit-code", old, commit, "--", "scripts",
                        "streamvl", "pyproject.toml", "uv.lock", "evals/ovo_videos.json",
                        ":(exclude)scripts/check_resume.py"], check=True)
        print(f"Resuming {old} directly on H100 with launcher {commit}", flush=True)
        evaluate.remote(old, full)
    else:
        pipeline.remote(commit, full)
