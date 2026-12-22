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

Prefill is nearly all of the cached time and grows with the window. Language memory removes that.

### Language memory

`MemorySession` in `streamvl/memory.py` also runs each pair through the language model as it arrives. `ask_memory` continues from that state, then rolls it back. Full attention rolls back by dropping its newest entries. Linear attention overwrites a fixed-size state, so its 52 MB are copied before each question (0.15 ms) and restored after (0.13 ms).

```sh
uv run scripts/language_memory.py data/kitchen.mp4 "What is happening right now?"
```

Pass a longer video and `--history 10 58 300 600 1080` for the table below. That run takes about two minutes. p50 of 10 questions, 3 for the 300 s re-prefill:

| History | Tokens | Re-prefill TTFT | Memory TTFT | Each new token | Ingest per video second |
|---|---|---|---|---|---|
| 10 s | 2,284 | 121 ms | 18 ms | 11.0 ms | 30 ms |
| 58 s | 13,276 | 797 ms | 18 ms | 10.9 ms | 33 ms |
| 300 s | 68,894 | 5,250 ms | 19 ms | 11.3 ms | 41 ms |
| 600 s | 137,894 | not run | 20 ms | 12.3 ms | 53 ms |
| 1080 s | 248,374 | not run | 24 ms | 14.5 ms | 72 ms |

Both changes in `streamvl/attention.py` were needed to get there. At 600 s, TTFT was 129 ms with stock Transformers, 103 ms after preallocating the key/value buffer, and 20 ms after switching to the Flash kernel. Stock ran out of the 32 GB of GPU memory before 1080 s.

Limits: memory always covers everything since it started, because old frames cannot be removed from linear-attention state. The context fills after about 19 minutes. `restart(start)` then rebuilds from cached vision embeddings. Ingest is still measured unpaced, 

### Accuracy

`evals/kitchen.json` has 20 "right now" questions and 36 about the past (13 distinct, asked at several delays) over 18 minutes of one kitchen video. The key was written from sampled frames before running the model. Wrong options are mostly things that really happened earlier, so a stale answer scores as wrong. `scripts/accuracy.py` asks each question with the four options rotated and compares history lengths. The source video is not in the repo.

```sh
uv run scripts/accuracy.py path/to/16_17_360p.mp4                      # about 2 minutes
uv run scripts/accuracy.py path/to/16_17_360p.mp4 --windows 10 60 300  # about 4 minutes
```

| Question | No video | Last 10 s | Last 60 s | Full history |
|---|---|---|---|---|
| "What is the person doing right now?" | 41% | 85% | 68% | 59% |
| "... in the latest frames?" | 40% | 100% | 91% | 78% |
| "It is now <T seconds>. ... right now?" | 39% | 100% | 99% | 94% |
| Timestamp and "latest frames" together | 38% | 100% | 100% | 98% |
| Past events | 31% | 40% | 40% | 89% |

With the last 300 s, past events score 68%: 92% when the event is inside the window, 35% when it is not. Chance is 25%.

Long history makes a plain "right now" question stale. Stating the time of the newest frames nearly removes that, for a few extra prompt tokens. Free-form answers, graded by hand, show the same pattern: 2 of 20 right with full history, 15 of 20 with the timestamp. With the last 10 s it is 15 and 19 of 20.

This is one video and a small set, so treat differences of a few points as noise. Whether the timestamp affects questions about the past is not tested.

Next, replay in real time, so questions and new frames compete for the GPU, and measure processing lag.

Start with one NVIDIA GPU, then compare Apple Silicon and cloud GPUs once the workload is reproducible.
