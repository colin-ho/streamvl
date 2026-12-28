"""Single detached CPU coordinator, four isolated GPU workers, CPU summary."""
import os
import subprocess
import modal
from modal_confirmation import image,volume,base,run

app=modal.App("streamvl-omission-full")
image=image.add_local_python_source("modal_confirmation")
output=modal.Volume.from_name("streamvl-omission-full-v1",create_if_missing=True)
mounts={"/cache":volume.with_mount_options(read_only=True),"/out":output}
script="scripts/omit_full.py"


@app.function(image=image,volumes=mounts,cpu=2,memory=8192,single_use_containers=True,timeout=600)
def cpu(stage,revision):
    run(script,stage,"/out/"+revision,revision)
    output.commit()


@app.function(image=image,volumes=mounts,gpu="H100!",cpu=4,memory=32768,
              max_containers=4,single_use_containers=True,timeout=5400,retries=0)
def worker(index,revision):
    os.environ.update(HF_HUB_OFFLINE="1",TRITON_CACHE_DIR=f"/out/triton-{index}")
    cmd=[str(base/".venv/bin/python"),script,"worker","/out/"+revision,revision,str(index)]
    with subprocess.Popen(cmd,cwd=base,stdout=subprocess.PIPE,text=True) as proc:
        for line in proc.stdout:
            print(f"OMIT-{index} {line}",end="",flush=True)
            if line.startswith("VIDEO "):
                output.commit()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode,cmd)
    output.commit()
    return index


@app.function(image=image,nonpreemptible=True,cpu=.125,memory=512,timeout=6800,scaledown_window=2)
def coordinate(revision):
    print("START",revision,flush=True)
    cpu.remote("layout",revision)
    done=list(worker.map(range(4),[revision]*4,return_exceptions=True))
    if done!=list(range(4)):
        raise RuntimeError(f"Worker failure: {done}")
    cpu.remote("merge",revision)
    print("FULL COMPLETE",flush=True)


@app.local_entrypoint()
def main():
    if not (os.environ.get("MODAL_PROFILE") and os.environ.get("MODAL_ENVIRONMENT")):
        raise RuntimeError("Set MODAL_PROFILE and MODAL_ENVIRONMENT, so this can't launch in the wrong workspace")
    if subprocess.check_output(["git","status","--porcelain"]):
        raise RuntimeError("commit changes first")
    coordinate.remote(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
