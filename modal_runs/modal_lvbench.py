"""LVBench long-history run on H100s, detached. Videos stay on their own Modal volume.

LVBench is CC BY-NC-SA 4.0 (no commercial use). The mirror is pinned to one revision.
"""
import os
import subprocess
import modal
from modal_confirmation import base, image, volume

app = modal.App("streamvl-lvbench")
image = image.add_local_python_source("modal_confirmation")
output = modal.Volume.from_name("streamvl-lvbench-v1", create_if_missing=True)
MIRROR = "https://huggingface.co/datasets/lmms-eval/LVBench/resolve/a2ee023e44e4bc39c5f66442d63fee365370b4de/video_chunks/"
common = dict(image=image, retries=0, single_use_containers=True, scaledown_window=2,
              volumes={"/cache": volume.with_mount_options(read_only=True), "/out": output})
gpu = dict(gpu="H100!", cpu=12, memory=65536, **common)


def run(*args):
    os.environ.update(HF_HUB_OFFLINE="1", TRITON_CACHE_DIR="/tmp/triton",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    try:
        subprocess.run([str(base / ".venv/bin/python"), "scripts/lvbench.py", *map(str, args)],
                       cwd=base, check=True)
    finally:
        output.commit()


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
    run("select")


@app.function(timeout=3600, cpu=.25, memory=512, **common)
def prepare():
    got = [v for part in fetch.map(range(1, 15)) for v in part]
    print("ALL FETCHED", len(got), len(set(got)), flush=True)
    select.remote()


@app.function(timeout=2400, max_containers=2, **gpu)
def smoke(job, name):
    run(job, name, *((0, 1, "smoke") if job == "recall" else ()))


@app.function(timeout=7200, max_containers=8, **gpu)
def recall(index, workers, name):
    run("recall", name, index, workers)


@app.function(timeout=9000, cpu=.25, memory=512, **common)
def full(name, workers=8):
    for i, r in enumerate(recall.starmap([(i, workers, name) for i in range(workers)], return_exceptions=True)):
        print("SHARD", i, "failed: " + repr(r)[:300] if isinstance(r, Exception) else "ok", flush=True)
    print("ALL SHARDS RETURNED", flush=True)


@app.function(timeout=300, cpu=4, memory=4096, **common)
def look(name):
    """Frames in the middle of the evidence for a few questions, to check the times by eye."""
    code = """
import json, sys
from pathlib import Path
from streamvl.video import sample_frames
from PIL import Image, ImageDraw
rows = [q for q in json.loads(Path('/out/questions.json').read_text()) if q['column'] != 'later']
pick = [next(q for q in rows if 'dog that plays the piano' in q['question'])] + rows[20::60][:7]
sheet = Image.new('RGB', (1280, 8 * 200), 'white')
for n, q in enumerate(pick):
    a, b = q['evidence']
    for m, t in enumerate((a, (a + b) / 2, b)):
        i = int(2 * t)
        f = next(f for _, f, _ in sample_frames(f"/out/videos/{q['video']}.mp4", i, i + 1))
        sheet.paste(Image.fromarray(f.transpose(1, 2, 0)).resize((320, 176)), (m * 320, n * 200))
    d = ImageDraw.Draw(sheet)
    text = f"{q['evidence']} {q['question']} -> {q['answer']}"
    for k in range(0, min(len(text), 440), 44):
        d.text((970, n * 200 + 4 + k // 44 * 14), text[k:k + 44], fill='black')
sheet.save(sys.argv[1])
print('LOOKED')
"""
    subprocess.run([str(base / ".venv/bin/python"), "-c", code, f"/out/{name}/look.png"], cwd=base, check=True)
    output.commit()
