# Real-video first-prefill backend comparison

Compare automatic dispatch with FlashAttention forced only for the first
video append of each new LM state. All subsequent appends, questions and
vision encoding use the original paths. The override is scoped to the
experiment process. Live inference and the default evaluator are unchanged.

[Modal comparison](https://modal.com/apps/eventual-inc/dev-colin/ap-Y5huZfs4BjseZqbpk75Sfw)
at 7d77a49. One H100 80 GB, 4 CPUs, 32 GiB host memory, PyTorch
2.11.0+cu128. Read-only inputs, temporary compilation cache. Detached
command `MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_flash.py::compare`.
Authorized up to 15 minutes, about $1.07 GPU credits. Function timeout
870 seconds, no application retries. Monitor application logs and task
count. Each completed video emits eight PAIRED JSON rows.

## Method

- Reuse [the eight original prefixes and four policies](OMISSION.md).
  Alternate the backend order within paired trials. Run the same warm-up
  and exact keep-all check under each backend. The first 16 seconds of
  video 101 warm the dense 916-token and sparse 643-token first chunks.
- First-append time covers the synchronized MemorySession append, including
  position generation, packing, context manager and all LM layers. It
  excludes the preceding vision encoding and selection. The isolated
  [attention probe](OMISSION_TRACE.md) timed only one attention call.
- Compare each video's first sparse policy across backends. Count each
  new sparse starting length once. The other sparse policy uses that
  same length again. Compare all question scores and rotated argmax
  choices across backends, and check per-group counts, prefix lengths,
  positions and logical cache sizes. One timing per condition per video
  means small differences can be noise. These development videos have
  been used previously.

## Result

All 64 trials completed. Both keep-all checks passed and the paired
runs matched on token counts, positions, prefix lengths and KV sizes.
Recompute with `python3 scripts/flash_report.py evals/omit-flash-h100.jsonl`.

| Policy | Auto prefill → Flash (s) | Auto total → Flash (s) | Auto score → Flash | Changed choices |
|---|---:|---:|---:|---:|
| Fresh | 15.45 → 14.83 | 52.63 → 51.50 | 91.97% → 92.73% | 1/129 |
| Reuse | 15.07 → 14.83 | 52.24 → 51.42 | 92.73% → 92.73% | 0/129 |
| Omission | 18.37 → 15.45 | 55.37 → 53.02 | 92.88% → 91.97% | 3/129 |
| Random omission | 16.49 → 15.02 | 53.46 → 52.52 | 90.45% → 90.45% | 0/129 |

For the six first encounters with new sparse lengths, median first append
dropped from 1,000 to 131 ms. All six improved. Summed runtime over the
four policies dropped from 213.70 to 208.45 s. Flash reduced omission's
startup cost, yet omission still took 3% longer than fresh under Flash.
Four of 516 rotated answers changed. One example on ovo_1384 under fresh
video moved B from 24.5 to 24.375 while D stayed at 24.5. The first-max
tie break changed from B to D. Use consistent settings in comparisons.
This small pilot cannot establish accuracy equivalence.

The app ran 9m46s on 23 December 2026. Modal confirmed zero tasks, no
retries. Estimated GPU cost $0.70 by app lifetime. See the
[blockwise attention demo](docs/attention.html) for an arithmetic example.
