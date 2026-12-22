# streamvl

How much video can a frozen Qwen3.5-4B process while staying current and answering questions accurately?

## Start on the NVIDIA machine

Run the read-only environment check with Python 3.9 or newer. It needs no third-party packages and works before PyTorch is installed.

```sh
python3 scripts/probe.py
```

The JSON report includes GPU model, memory, driver and the current Python environment's PyTorch CUDA support. A missing PyTorch install is expected on a fresh machine.

Then measure the hardware ceilings. This needs PyTorch with CUDA, takes a few seconds and writes raw samples to `results/`.

```sh
python scripts/microbench.py
```

## Next Codex session

Start here and read BENCHMARK.md. Run the probe, explain the results, then build and test a minimal Hugging Face Transformers baseline for one local video and one question. Choose dependencies compatible with the GPU machine and record the exact environment. Keep the weights frozen. Teach one systems concept at a time, using actual measurements. The user is comfortable with systems engineering and learning ML.

## Status

The environment probe and hardware microbenchmarks are done. Model inference is next. Start with one NVIDIA GPU, then compare Apple Silicon and cloud GPUs once the workload is reproducible.
