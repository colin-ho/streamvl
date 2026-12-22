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

The engine in `streamvl/engine.py` recomputes the whole window for every question. Its output matches Hugging Face `generate` token for token on the test questions. Measured on an RTX 5090 at 2 frames/s and 640 x 352, p50 in ms:

| Stage | 10 s, reference | 10 s, fast kernel | 58 s, reference | 58 s, fast kernel |
|---|---|---|---|---|
| Decode video | 38 | 38 | 156 | 154 |
| Preprocess | 20 | 20 | 110 | 111 |
| Transfer | 5 | 5 | 23 | 24 |
| Vision encoder | 54 | 54 | 328 | 328 |
| Prefill | 188 | 128 | 1164 | 786 |
| **Time to first token** | **304** | **245** | **1782** | **1404** |
| Each new token | 11.6 | 10.9 | 11.6 | 11.1 |

The 10 s columns use 20 runs and 2,200 visual tokens. The 58 s columns use 5 runs and 12,760. Select the kernel with `--linear-attention fla` (default) or `reference`.

The fast kernel is `flash-linear-attention`. Its first run compiles for about 25 seconds, then the result is cached on disk. Kernels differ by floating-point rounding, so greedy text can differ at exact ties. `causal-conv1d` is not installed because building it needs `nvcc`.

### Vision cache

`VideoSession` in `streamvl/session.py` encodes each frame pair once as it arrives, then answers questions from the stored embeddings. Any window on pair boundaries works. Sampling rate and resolution are fixed per session.

```sh
uv run scripts/vision_cache.py data/kitchen.mp4 "What food was the person cutting?"
```

| Window | Uncached TTFT p50 | Cached TTFT p50 | Speedup |
|---|---|---|---|
| 10 s | 248 ms | 129 ms | 1.9x |
| 30 s | 718 ms | 397 ms | 1.8x |
| 58 s | 1408 ms | 797 ms | 1.8x |

Ingest costs about 12 ms per second of video, 8 of them in the vision encoder, and stores 1.1 MB. It was measured unpaced, so queueing and processing lag are not covered yet. A pair encoded alone differs from the same pair in a batch only by rounding (0.2% relative error).

Prefill is now nearly all of the cached time and still grows with history. Next, reuse language state between questions.

Start with one NVIDIA GPU, then compare Apple Silicon and cloud GPUs once the workload is reproducible.
