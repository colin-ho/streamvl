# StreamVL

Code and measurements behind [Answering questions about live video in real time](https://colin-ho.github.io/streamvl/).

StreamVL runs a frozen Qwen3.5-4B on a live video stream. As frames arrive, it caches their visual embeddings and extends the language model state, so a question only has to prefill its own tokens.

| One minute of video, one H100 | Time to first token |
|---|---|
| No caching, from decoded frames | 702 ms |
| Visual embeddings cached | 407 ms |
| Visual embeddings and language model state cached | 65 ms |

The post covers the cost of ingesting video, accuracy on questions about video from 25 minutes earlier, and dropping visual tokens.

## Run it

You need a Linux machine with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). The first run downloads 9.3 GB of weights.

```sh
uv sync
python3 scripts/probe.py                  # check the GPU and driver
uv run scripts/language_memory.py clip.mp4 "What is happening right now?"
uv run pytest
```

Tests that need a GPU or a local clip are skipped without one.

## Where the post's results come from

Paid GPU runs go through a wrapper in `modal_runs/`, which calls the script of the same name unless noted. The last two in this table ran directly on a GPU machine.

| Result | Script |
|---|---|
| Time to first token from the file, decoded frames and each cache | `scripts/comparisons.py latency` |
| Questions asked 25 minutes later (LVBench) | `scripts/lvbench.py` |
| 60 frame pairs instead of the full history | `scripts/comparisons.py sparse` |
| Dropping tokens at random and by similarity, 1,151 questions | `scripts/omit_full.py` (`modal_full.py`) |
| Lower frame rates and resolutions, 1,151 questions | `scripts/compelling.py accuracy` |
| Baseline accuracy, held-out videos, streams per GPU | `scripts/limits.py` |
| Token dropping on a live stream | `scripts/live_omission.py` (`modal_live.py`) |
| 1 fps plus the newest pair, ingestion and latency | `scripts/recall.py timing` |
| Similarity between consecutive frame pairs | `scripts/redundancy.py` |
| Frame rates from 0.25 to 8 fps | `scripts/streamingbench.py` |

The post's first-minute latency chart and complete-caption times came from an earlier script that isn't in this repo. `scripts/comparisons.py latency` repeats the one-minute point.

Two earlier long-history tests, `scripts/compelling.py history` and `scripts/recall.py recall`, put unrelated video around short clips. The post uses LVBench instead.

To rerun something on Modal, set `MODAL_PROFILE` and `MODAL_ENVIRONMENT` to your own workspace. These commands cost money:

```sh
modal run modal_runs/modal_confirmation.py::prepare                    # download the benchmarks
modal run --detach modal_runs/modal_live.py::smoke --name first-test   # a short run on one H100
```

## Layout

- `streamvl/`: the engine, the caches, frame-pair scheduling and the attention changes.
- `scripts/`: experiments and the reports that summarize them.
- `modal_runs/`: wrappers that run the experiments on Modal. [Notes on running them](docs/modal.md).
- `evals/`: question lists and per-question results from the earlier studies.
- `docs/studies/`: notes written during each study, with plans, results and dead ends.
- `tests/`: checks for the engine, scoring and reports.

## Data

The repo has no benchmark videos or annotation files, only question IDs and the model’s results. The scripts download them from [StreamingBench](https://github.com/THUNLP-MT/StreamingBench), [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [LVBench](https://huggingface.co/datasets/zai-org/LVBench), each under its own license. LVBench doesn't allow commercial use.
