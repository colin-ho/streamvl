"""One question format for StreamingBench and OVO-Bench, with fixed selection rules.

The rules use only annotations and file sizes, and were fixed before any model
saw the new footage:
- multiple choice, asked from 5 s (0.5 fps needs one whole pair) to 1080 s
  (2 fps fits in the context);
- videos divisible by five (StreamingBench) or hashing to a fifth (OVO-Bench) are
  held out;
- OVO-Bench drops files over 500 MB, questions whose key contradicts their own
  answer text, repeated options, repeated questions, two asked after their video
  ends, and the HLD task, whose key
  is always "Unable to answer".
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.streamingbench import load

ROOT = Path(__file__).resolve().parent.parent
OVO_ANNOTATIONS = ROOT / "data/ovo/ovo_bench_new.json"
OVO_DIGEST = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
OVO_VIDEOS = ROOT / "evals/ovo_videos.json"
FIRST, LAST, MAX_BYTES = 5, 1080, 500e6
OVO_TASKS = {"EPM": "Episodic memory", "ASI": "Action sequence", "STU": "Spatial understanding",
             "OJR": "Object recognition", "ATR": "Attribute recognition",
             "ACR": "Action recognition", "OCR": "Text recognition", "FPD": "Future prediction"}
RECALL = {"EPM", "ASI"}
PAST_END = {603, 1416}  # asked at 33 and 630.7 s of videos lasting 31.8 and 594.2 s


def streamingbench(first):
    """Development questions of one archive. The original one keeps its 240 s limit."""
    groups = load(ROOT / "data/sb/questions.csv", "dev", first, 240 if first == 201 else LAST)
    return [dict(id=q["id"], source=f"sb{first}", video=str(vid), time=q["time"],
                 kind="recall" if q["clue"] == "Prior" else "current", task=q["task"],
                 question=q["question"], answer=q["answer"], wrong=q["wrong"])
            for vid, qs in groups.items() for q in qs]


def ovo_held_out(video):
    return int(hashlib.sha256(video.encode()).hexdigest(), 16) % 5 == 0


def ovo(sizes, heldout=False, drops=None):
    """Selected questions. `sizes` maps every video in the release to its bytes."""
    raw = OVO_ANNOTATIONS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OVO_DIGEST:
        raise ValueError("OVO-Bench annotations changed; check the rules before updating the digest")
    drops = Counter() if drops is None else drops
    plain = lambda s: s.strip().strip(".").lower()
    seen, items = set(), []
    for x in json.loads(raw):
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
                          task=OVO_TASKS[x["task"]], question=x["question"],
                          answer=answer, wrong=wrong))
    return items


def questions(source):
    if source != "ovo":
        return streamingbench(int(source[2:]))
    index = json.loads(OVO_VIDEOS.read_text())
    items = ovo(defaultdict(lambda: float("inf"), {n: s for n, (_, s) in index["files"].items()}))
    if len(items) != index["questions"]:
        raise ValueError("selection no longer matches evals/ovo_videos.json")
    return items


def path(item):
    if item["source"] == "ovo":
        return ROOT / "data/ovo/videos" / item["video"]
    return ROOT / f"data/sb/videos/sample_{item['video']}/video.mp4"
