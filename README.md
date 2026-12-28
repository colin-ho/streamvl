# StreamVL

Code and measurements behind [Answering questions about live video in real time](https://colin-ho.github.io/streamvl/).

StreamVL runs a frozen Qwen3.5-4B on a live video stream. As frames arrive, it caches their visual embeddings and extends the language model state, so a question only has to prefill its own tokens.

| One minute of video, one H100 | Time to first token | Complete answer |
|---|---|---|
| No caching | 673 ms | 1,026 ms |
| Visual embeddings cached | 418 ms | 772 ms |
| Visual embeddings and language model state cached | 40 ms | 390 ms |

## Run it

You need a Linux machine with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). Run `uv sync`, then `uv run python` from the repo's folder. The first run downloads 9.3 GB of weights.

```python
from streamvl.engine import Engine
from streamvl.session import MemorySession
from streamvl.video import stream_pairs

session = MemorySession(Engine())
for index, frames in stream_pairs("clip.mp4", end=60):  # two frames per second of video
    session.add_pair(index, frames)
answer = session.ask_memory("What is happening right now?")
print(answer.text, answer.ttft_ms)
```

## Layout

| | |
|---|---|
| `streamvl/engine.py` | The model, its attention changes and uncached requests |
| `streamvl/session.py` | The visual embedding and language model state caches |
| `streamvl/video.py` | Sampling frames from a video file |
| `experiments/latency.py` | Time to first token, complete answers, ingestion, memory and the cuDNN stall |
| `experiments/live.py` | Answering while frames arrive, streams per GPU, token dropping on an 18-minute stream |
| `experiments/accuracy.py` | Token dropping, frame rates and resolution on StreamingBench and OVO-Bench |
| `experiments/lvbench.py` | Questions asked 25 minutes later on LVBench |
| `experiments/data.py` | Benchmark questions and videos |
| `experiments/common.py` | Frame pairs, prefill, scoring and statistics |
| `experiments/modal_app.py` | Runs any of them on [Modal](https://modal.com) |
| `results/` | The recorded results |
| `tests/` | `uv run pytest`. GPU tests need `STREAMVL_CLIP`, the path of a 16:9 video of a minute or more |

## Reproduce the numbers

These print the post's numbers from `results/`, without a GPU:

```sh
uv run experiments/latency.py report
uv run experiments/live.py report
uv run experiments/accuracy.py report
uv run experiments/lvbench.py report
```

To measure again, use the commands at the top of each script. On Modal, this downloads the model and benchmarks, then makes a short test run on one H100:

```sh
modal run --detach experiments/modal_app.py::prepare
modal run --detach experiments/modal_app.py::gpu --args "latency curve first-test smoke"
```

## Data

`results/` has question IDs and the model's answers. The videos and questions come from [StreamingBench](https://github.com/THUNLP-MT/StreamingBench), [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [LVBench](https://huggingface.co/datasets/zai-org/LVBench), each under its own license. LVBench doesn't allow commercial use.
