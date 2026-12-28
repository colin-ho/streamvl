# First benchmark

Start with a prerecorded clip so every run sees identical frames. Use a monotonic clock to replay it at real-time speed. Never expose future frames to a query.

1. Run a single question through Qwen/Qwen3.5-4B. Record model revision, dtype, attention backend, hardware, software versions and peak allocated and reserved GPU memory. Separate startup and warm-up from steady state.
2. Begin with 2 sampled frames/s at 640 × 352. Check actual processor output, timestamps and visual token counts. Preserve pair boundaries across queries. For ten seconds with exactly 20 frames at that resolution, expect 2,200 merged visual tokens excluding delimiters and timestamps.
3. Ask the same scripted questions at fixed times across strategies. Include current appearance, a brief action and a past event. Keep a timestamped answer key. Report missed events separately.
4. Compare full history recomputation, a recent window, cached vision embeddings, then adaptive sampling. Test incremental language state separately. Verify cached output against uncached output for identical prefixes before attributing speedups to reuse.

## Measurements

- Query arrival to first generated token includes queueing. Report p50 and p95 plus sample count.
- Processing lag is elapsed replay time minus the timestamp of the most recent observation incorporated into model state. Record dropped frames and queue depth too.
- Time decode, preprocessing, transfers, vision, prefill and generation separately. Use CUDA events for GPU work and a host clock for end-to-end latency. Avoid synchronizing every operation during throughput runs.
- Report peak VRAM, memory growth, visual tokens/s, GPU time per video second and answer accuracy by history length. Log raw observations locally under results/.

Profile before optimizing. Later experiments can use codec motion vectors to choose frames and compare sparse visual updates against uniform pruning at equal token budgets.
