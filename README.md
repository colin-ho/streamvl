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

Tests that need a GPU are skipped without one. They also need `STREAMVL_CLIP`, the path of any 16:9 video of a minute or more.

## Where the post's results come from

| Result | Script |
|---|---|
| Time to first token, ingestion, memory, captions and the attention stall | `latency.py` |
| Answering while frames keep arriving | `realtime.py` |
| Questions asked 25 minutes later (LVBench) | `lvbench.py` |
| 60 frame pairs instead of the full history | `sparse.py` |
| Dropping tokens at random and by similarity | `token_budgets.py` |
| Lower frame rates and resolutions, and the GPU profile | `sampling.py` |
| Baseline accuracy, held-out videos and streams per GPU | `limits.py` |
| Token dropping on an 18-minute stream | `live_dropping.py` |
| 0.5 fps with and without the newest pair | `refresh_eval.py` |
| Frame rates from 0.25 to 8 fps | `streamingbench.py` |
| Similarity between consecutive frame pairs | `redundancy.py` |

The recorded timings are in `evals/latency/`. This prints the post's latency numbers from them, without a GPU:

```sh
uv run scripts/latency_report.py
```

The original code for the first-minute latency curve, the captions, the attention stall and the fixed token budgets was lost and has been rebuilt from the settings saved with the results. Their reports reproduce the published numbers from the original results, but the rebuilt measurement code hasn't been run on a GPU. Of those results, only the latency recordings are in this repo.

## Rerun on Modal

The post's numbers come from H100s on [Modal](https://modal.com). Each wrapper in `modal_runs/` lists its commands at the top. Set `MODAL_PROFILE` and `MODAL_ENVIRONMENT` to your own workspace first. These commands cost money:

```sh
modal run --detach modal_runs/modal_base.py::prepare                             # download the model and benchmarks
modal run --detach modal_runs/modal_live_dropping.py::smoke --name first-test   # a short run on one H100
```

`realtime.py` runs through `modal_latency.py`. `refresh_eval.py`, `streamingbench.py` and `redundancy.py` have no wrapper and run directly on a GPU machine. Get their videos with `uv run scripts/fetch_videos.py sb201`, or `sb101` and `ovo`.

## Layout

- `streamvl/`: the engine, the caches, frame-pair scheduling and the attention changes.
- `scripts/`: the experiments. A `_report.py` file turns one experiment's results into the post's numbers.
- `modal_runs/`: wrappers that run the experiments on Modal.
- `evals/`: recorded timings, question IDs and per-question results.
- `tests/`: checks for the engine, scoring and reports.

## Data

The repo has no benchmark videos or annotation files, only question IDs and the model’s results. The scripts download them from [StreamingBench](https://github.com/THUNLP-MT/StreamingBench), [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) and [LVBench](https://huggingface.co/datasets/zai-org/LVBench), each under its own license. LVBench doesn't allow commercial use.
