"""The StreamingBench and OVO-Bench questions, and downloading only the videos they need.

  python experiments/data.py {sb101,sb201,ovo,heldout}

The selection rules use only annotations and file sizes, and were fixed before any model saw the footage:
- multiple choice, asked from 5 s (0.5 fps needs one whole pair) to 1080 s (2 fps fits in the context);
- videos divisible by five (StreamingBench) or hashing to a fifth (OVO-Bench) are held out;
- OVO-Bench drops files over 500 MB, questions whose key contradicts their own answer text, repeated
  options, repeated questions, two asked after their video ends, and the HLD task, whose key is always
  "Unable to answer".

The accuracy tables use sb101 and ovo: 1,151 questions. sb201 is the frame rate pilot, up to 240 s.
"""
import ast
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SB_QUESTIONS, OVO_QUESTIONS = DATA / "sb/questions.csv", DATA / "ovo/ovo_bench_new.json"
SB_DIGEST = "0121417a71e1dcf367222ae97e9512e3e99725d72e60d50760a050816ccd58da"
OVO_DIGEST = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
OVO_VIDEOS = Path(__file__).with_name("ovo_videos.json")  # where each selected file sits in the archive

HUB = "https://huggingface.co/datasets/"
OVO = HUB + "JoeLeelyf/OVO-Bench/resolve/fec29e3385747b5642d995370143ba92d2819bd2/src_videos.tar.parta"
SB = HUB + "mjuicem/StreamingBench/resolve/48872fa707124474ce4c5172ddc58efb8bc88058/"
ANNOTATIONS = (
    (SB_QUESTIONS, SB_DIGEST, HUB + "mjuicem/StreamingBench/resolve/main/StreamingBench/Real_Time_Visual_Understanding.csv"),
    (OVO_QUESTIONS, OVO_DIGEST, "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/"
                                "c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json"))

FIRST, LAST, MAX_BYTES = 5, 1080, 500e6
OVO_TASKS = {"EPM": "Episodic memory", "ASI": "Action sequence", "STU": "Spatial understanding",
             "OJR": "Object recognition", "ATR": "Attribute recognition",
             "ACR": "Action recognition", "OCR": "Text recognition", "FPD": "Future prediction"}
RECALL = {"EPM", "ASI"}
PAST_END = {603, 1416}  # asked at 33 and 630.7 s of videos lasting 31.8 and 594.2 s


# ---- selecting questions

def annotations(file, digest):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{file.name} changed; check the rules before updating its digest")
    return raw


def seconds(stamp):
    fields = list(map(int, stamp.split(":")))
    if len(fields) not in (2, 3) or not all(0 <= x < 60 for x in fields[-2:]):
        raise ValueError(stamp)
    return sum(x * 60**i for i, x in enumerate(reversed(fields)))


def streamingbench(first, heldout=False):
    """Questions on the 50 videos from `first`. The pilot's archive keeps its 240 s limit."""
    last, items = 240 if first == 201 else LAST, []
    for row in csv.DictReader(io.StringIO(annotations(SB_QUESTIONS, SB_DIGEST).decode(), newline="")):
        video, time = int(row["question_id"].rsplit("_", 2)[1]), seconds(row["time_stamp"])
        if not first <= video < first + 50 or not FIRST <= time <= last or (video % 5 == 0) != heldout:
            continue
        options = ast.literal_eval(row["options"])
        if len(options) != 4 or any(not s.startswith(c + ".") for s, c in zip(options, "ABCD")):
            raise ValueError(row["question_id"])
        options = [s[2:].strip() for s in options]
        if len(set(options)) != 4:
            raise ValueError(row["question_id"])
        answer = options.pop("ABCD".index(row["answer"]))
        items.append(dict(id=row["question_id"], source=f"sb{first}", video=str(video), time=time,
                          kind="recall" if row["temporal_clue_type"] == "Prior" else "current",
                          task=row["task_type"], question=row["question"], answer=answer, wrong=options))
    return sorted(items, key=lambda q: (int(q["video"]), q["time"]))


def ovo_held_out(video):
    return int(hashlib.sha256(video.encode()).hexdigest(), 16) % 5 == 0


def ovo(sizes, heldout=False, drops=None):
    """Selected questions. `sizes` maps every video in the release to its bytes."""
    drops = Counter() if drops is None else drops
    plain = lambda s: s.strip().strip(".").lower()
    seen, items = set(), []
    for x in json.loads(annotations(OVO_QUESTIONS, OVO_DIGEST)):
        if x["task"] not in OVO_TASKS:
            drops["task not used"] += 1
            continue
        options, said = [plain(o) for o in x["options"]], plain(x["answer"])
        key = (x["video"], x["realtime"], x["question"])
        why = ("outside 5-1080 s" if not FIRST <= x["realtime"] <= LAST else
               "file over 500 MB" if sizes[x["video"]] > MAX_BYTES else
               "repeated options" if len(set(options)) < len(options) else
               "asked after the video ends" if x["id"] in PAST_END else
               "key contradicts answer" if said in options and options[x["gt"]] != said else
               "repeated question" if key in seen else
               "other split" if ovo_held_out(x["video"]) != heldout else None)
        if why:
            drops[why] += 1
            continue
        seen.add(key)
        wrong = list(x["options"])
        answer = wrong.pop(x["gt"])
        items.append(dict(id=f"ovo_{x['id']}", source="ovo", video=x["video"], time=x["realtime"],
                          kind="recall" if x["task"] in RECALL else "current",
                          task=OVO_TASKS[x["task"]], question=x["question"], answer=answer, wrong=wrong))
    return items


def questions(source):
    """The questions of one source, by video and time. `heldout` needs its download first."""
    if source == "heldout":
        return json.loads((DATA / "heldout.json").read_text())
    if source != "ovo":
        return streamingbench(int(source[2:]))
    index = json.loads(OVO_VIDEOS.read_text())
    items = ovo(defaultdict(lambda: float("inf"), {n: s for n, (_, s) in index["files"].items()}))
    if len(items) != index["questions"]:
        raise ValueError(f"selection no longer matches {OVO_VIDEOS.name}")
    return items


def path(item):
    return DATA / ("ovo/videos/" + item["video"] if item["source"] == "ovo" else
                   f"sb/videos/sample_{item['video']}/video.mp4")


# ---- downloading byte ranges of the published archives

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
    """One seekable file stored in parts: [(url, bytes)]."""

    def __init__(self, parts):
        self.parts, self.size, self.at = parts, sum(n for _, n in parts), 0

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        start = self.at
        for url, size in self.parts:
            if start < size:
                length = min(len(buffer), size - start)
                buffer[:length] = read_range(url, start, length)
                self.at += length
                return length
            start -= size
        return 0


def ovo_archive(index, buffer):
    """The OVO-Bench tar, which is uncompressed and split into parts."""
    return io.BufferedReader(Remote([(OVO + "abcde"[i], n) for i, n in enumerate(index["parts"])]), buffer)


def save(file, size, source):
    """Write through a temporary name, so an interrupted file is never mistaken for a whole one."""
    file.parent.mkdir(parents=True, exist_ok=True)
    partial, left = file.with_name(file.name + ".part"), size
    with partial.open("wb") as f:
        while left and (data := source.read(min(left, 1 << 24))):
            f.write(data)
            left -= len(data)
    if left:
        raise OSError(f"{file}: wrong size")
    os.replace(partial, file)


def fetch_video(item, index):
    file = path(item)
    if item["source"] == "ovo":
        start, size = index["files"][item["video"]]
        if not file.exists() or file.stat().st_size != size:
            archive = ovo_archive(index, 1 << 24)
            archive.seek(start)
            save(file, size, archive)
    elif not file.exists():
        first = (int(item["video"]) - 1) // 50 * 50 + 1
        url = SB + urllib.parse.quote(f"Real-Time Visual Understanding_{first}-{first+49}.zip")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            size = int(r.headers["Content-Range"].split("/")[1])
        with zipfile.ZipFile(io.BufferedReader(Remote([(url, size)]), 1 << 23)) as z:
            info = z.getinfo(f"sample_{item['video']}/video.mp4")
            with z.open(info) as source:
                save(file, info.file_size, source)


def fetch_questions():
    for file, digest, url in ANNOTATIONS:
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{url} changed")
        save(file, len(data), io.BytesIO(data))


def select_heldout(index):
    """Choose the held-out questions, after listing the whole OVO-Bench archive to find their videos."""
    found = {}
    with tarfile.open(fileobj=ovo_archive(index, 1 << 12), mode="r:") as tar:
        for m in tar:
            if m.isfile():
                found[m.name] = [m.offset_data, m.size]
    known = next(iter(index["files"]))
    prefix = next(n for n in found if n.endswith("/" + known))[:-len(known)]
    files = {n[len(prefix):]: v for n, v in found.items() if n.startswith(prefix)}
    if any(files.get(n) != v for n, v in index["files"].items()):
        raise ValueError(f"offsets disagree with {OVO_VIDEOS.name}")
    index["files"] = files
    items = ovo({n: s for n, (_, s) in files.items()}, heldout=True)
    items += [q for first in (101, 201) for q in streamingbench(first, heldout=True)]
    used = {(s, q["video"]) for s in ("sb101", "sb201", "ovo") for q in questions(s)}
    if used & {(q["source"], q["video"]) for q in items}:
        raise ValueError("a held-out video is in the development set")
    (DATA / "heldout.json").write_text(json.dumps(items) + "\n")
    return items


def fetch(source, workers=8):
    fetch_questions()
    index = json.loads(OVO_VIDEOS.read_text())
    items = select_heldout(index) if source == "heldout" else questions(source)
    videos = list({(q["source"], q["video"]): q for q in items}.values())
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda q: fetch_video(q, index), videos), 1):
            if i % 20 == 0 or i == len(videos):
                print(f"{i}/{len(videos)} videos for {len(items)} questions", flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1])
