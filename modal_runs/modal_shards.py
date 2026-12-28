"""Resume only the OVO confirmation on four separate H100 workers."""
import os
import subprocess
import modal
from modal_confirmation import image, volume, run, base, store

app = modal.App("streamvl-ovo-shards")
image = image.add_local_python_source("modal_confirmation")
revision = "c008e968008029e27af401e3c5d3703772aa5db7"
out = store / "results" / revision
mounts = {"/cache": volume}
script = "scripts/ovo_shards.py"


@app.function(image=image, volumes=mounts, cpu=2, memory=8192, single_use_containers=True, timeout=1200)
def cpu_stage(stage):
    run(script, stage, out, revision)
    if stage == "merge":
        run("scripts/token_reuse_confirm.py", out/"sb101.jsonl", out/"ovo-merged.jsonl",
            "--baseline", out/"baseline-sb101.jsonl", out/"baseline-ovo.jsonl", "--out", out)
    volume.commit()


@app.function(image=image, volumes=mounts, gpu="H100!", cpu=4, memory=32768,
              single_use_containers=True, max_containers=4, timeout=10800)
def shard(index):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR=f"/cache/triton-ovo-{index}")
    run("-c", "import torch; print(torch.cuda.get_device_name(), torch.__version__)")
    cmd = [str(base/".venv/bin/python"), script, "worker", str(out), revision, str(index)]
    with subprocess.Popen(cmd, cwd=base, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(f"OVO-{index} {line}", end="", flush=True)
            if " min " in line:
                volume.commit()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    volume.commit()
    return index


@app.function(image=image, nonpreemptible=True, cpu=0.125, memory=512, timeout=14400, scaledown_window=2)
def coordinate(launcher: str):
    print(f"Launching {launcher} for evaluation {revision}", flush=True)
    cpu_stage.remote("layout")
    done = list(shard.map(range(4), return_exceptions=True))
    if done != list(range(4)):
        raise RuntimeError(f"Shard failures: {done}")
    cpu_stage.remote("merge")
    print("Verified and scored all four shards", flush=True)


@app.local_entrypoint()
def main():
    if not (os.environ.get("MODAL_PROFILE") and os.environ.get("MODAL_ENVIRONMENT")):
        raise RuntimeError("Set MODAL_PROFILE and MODAL_ENVIRONMENT, so this can't launch in the wrong workspace")
    if subprocess.check_output(["git","status","--porcelain"]):
        raise RuntimeError("commit changes before launching")
    subprocess.run(["git","diff","--exit-code",revision,"HEAD","--","scripts","streamvl","uv.lock",
                    "pyproject.toml","evals/ovo_videos.json",":(exclude)scripts/check_resume.py",
                    ":(exclude)scripts/ovo_shards.py"],check=True)
    coordinate.remote(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
