"""Fetch the questions and only the evaluation videos, by reading byte ranges of the published archives.

OVO-Bench ships one uncompressed tar split into parts, and evals/ovo_videos.json
records where each selected file sits in it. StreamingBench ships ZIPs, whose
index can be read remotely. Held-out videos come from `limits.py fetch` instead.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.questions import OVO_ANNOTATIONS, OVO_DIGEST, OVO_VIDEOS, streamingbench
from scripts.streamingbench import DIGEST, QUESTIONS, video

HUB = "https://huggingface.co/datasets/"
OVO = HUB + "JoeLeelyf/OVO-Bench/resolve/fec29e3385747b5642d995370143ba92d2819bd2/src_videos.tar.parta"
SB = HUB + "mjuicem/StreamingBench/resolve/48872fa707124474ce4c5172ddc58efb8bc88058/"


ANNOTATIONS = (
    (QUESTIONS, DIGEST, HUB + "mjuicem/StreamingBench/resolve/main/StreamingBench/Real_Time_Visual_Understanding.csv"),
    (OVO_ANNOTATIONS, OVO_DIGEST, "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/"
                                  "c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json"))


def read_range(url, start, length):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start+length-1}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            if r.status == 206 and len(data) == length:
                return data
        except OSError:
            if attempt == 4:
                raise
    raise OSError(f"short read from {url}")


class Remote(io.RawIOBase):
    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.url, self.at = url, 0

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.at)
        if length <= 0:
            return 0
        buffer[:length] = read_range(self.url, self.at, length)
        self.at += length
        return length


def save(path, size, copy):
    """Write through a temporary name, so an interrupted file is never mistaken for a whole one."""
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with partial.open("wb") as f:
        copy(f)
    if partial.stat().st_size != size:
        raise OSError(f"{path}: wrong size")
    os.replace(partial, path)


def fetch_ovo(name, folder, index, chunk=1 << 24):
    start, size = index["files"][name]

    def copy(f):
        offset, left, part = start, size, 0
        while offset >= index["parts"][part]:
            offset -= index["parts"][part]
            part += 1
        while left:
            length = min(chunk, left, index["parts"][part] - offset)
            f.write(read_range(OVO + "abcde"[part], offset, length))
            offset, left = offset + length, left - length
            if offset == index["parts"][part]:
                part, offset = part + 1, 0
    save(folder / name, size, copy)


def fetch_sb(vid, folder):
    if (folder / f"sample_{vid}/video.mp4").exists():
        return
    first = (vid - 1) // 50 * 50 + 1
    url = SB + urllib.parse.quote(f"Real-Time Visual Understanding_{first}-{first+49}.zip")
    with zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 23)) as z:
        info = z.getinfo(f"sample_{vid}/video.mp4")
        with z.open(info) as source:
            save(folder / info.filename, info.file_size,
                 lambda f: shutil.copyfileobj(source, f, 1 << 23))


def fetch_questions():
    for file, digest, url in ANNOTATIONS:
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{url} changed")
        save(file, len(data), lambda f: f.write(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("ovo", "sb101", "sb201"))
    p.add_argument("--limit", type=int, help="only the smallest N (OVO) or first N (StreamingBench)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    fetch_questions()
    if a.source == "ovo":
        index = json.loads(OVO_VIDEOS.read_text())
        names = sorted(index["files"], key=lambda n: index["files"][n][1])
        job, folder = (lambda n: fetch_ovo(n, folder, index)), ROOT / "data/ovo/videos"
    else:
        names = sorted({q["video"] for q in streamingbench(int(a.source[2:]))})
        job, folder = (lambda n: fetch_sb(int(n), folder)), video(0).parent.parent
    names = names[:a.limit]
    with ThreadPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(job, names), 1):
            if i % 20 == 0 or i == len(names):
                print(f"{i}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
