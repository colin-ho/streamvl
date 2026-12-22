# streamvl

How much video can a frozen Qwen3.5-4B process while staying current and answering questions accurately?

## Start on the NVIDIA machine

Run the read-only environment check with Python 3.9 or newer. It needs no third-party packages and works before PyTorch is installed.

```sh
python3 scripts/probe.py
```

The JSON report includes GPU model, memory, driver and the current Python environment's PyTorch CUDA support. A missing PyTorch install is expected on a fresh machine.

Install the pinned environment, then measure the hardware ceilings. This takes a few seconds and writes raw samples to `results/`.

```sh
uv sync
uv run scripts/microbench.py
```

Run the baseline on a local clip. The first run downloads 9.3 GB of weights.

```sh
uv run scripts/baseline.py data/kitchen.mp4 "What is the person cutting?" --start 28 --end 38
uv run pytest
```

The engine tests need a 60-second clip at `data/kitchen.mp4`, which is not in the repo. They are skipped without it.

## Next session

Read BENCHMARK.md and the baseline below. Keep the weights frozen. Teach one systems concept at a time, using actual measurements. The user is comfortable with systems engineering and learning ML.

## Status

The baseline engine in `streamvl/engine.py` recomputes the whole window for every question. Its output matches Hugging Face `generate` token for token. Measured on an RTX 5090 with 10 seconds of video at 2 frames/s and 640 x 352 (2,200 visual tokens, 20 runs):

| Stage | p50 ms |
|---|---|
| Decode video | 38 |
| Preprocess | 19 |
| Transfer | 5 |
| Vision encoder | 54 |
| Prefill | 188 |
| **Time to first token** | **302** |
| Each new token | 11.5 |

Linear attention takes 110 ms of prefill because Transformers falls back to a reference implementation that loops over 64-token chunks. An optimized kernel is the first thing to try. After that, reuse vision embeddings and language state between questions instead of recomputing them.

Start with one NVIDIA GPU, then compare Apple Silicon and cloud GPUs once the workload is reproducible.
