# Surviving-token scheduling pilot

Hypothesis before running: small sparse appends leave GPU capacity unused
or incur too much per-call overhead. A larger or adaptive batch could make
omission faster. Wall time cannot by itself establish hardware utilization.

Same eight development prefixes, questions, Qwen3.5-4B, 2 fps, 640×352,
cosine 0.80 and first-append FlashAttention as the omission experiments.
Fresh and omitted runs use fixed 1/2/4/8/16 groups. Omission also flushes
at the first complete group bringing surviving visual tokens to at least
880/1760/3520. Fresh budgets reproduce fixed 4/8/16 exactly because every
group has 220 tokens. All policies flush remaining groups at the question.
No live waiting limit in this offline experiment.

Compare 880 against omitted four and fresh four, then compare against
larger fixed batches on both sides. Seek at least 25% fewer visual tokens,
no more than two points of accuracy loss and lower elapsed time than a
well-batched fresh reference. Treat small differences and wide paired
intervals as inconclusive. Selection of best settings is exploratory.

One decode and vision pass per video. Charge that common time once per
schedule when estimating standalone total. Time each trial from new LM
session through final MC scoring. Include causal mask construction,
one mask transfer per question prefix, scheduling, packing, prefill and
rollback. Record CUDA allocation and active KV. No lookahead past a question.
Synchronize after each LM append. Randomize order with seed 42. Repeat
4, 16 and all three budgets in reverse order. Average per video across
repeats. Report choice changes relative to four groups in the same mode.

## Run record

[Detached job](https://modal.com/apps/eventual-inc/dev-colin/ap-n5sJ4MkwmtmPusZWBHWUGZ)
from commit 79e1fd1. One NVIDIA H100 80GB HBM3, PyTorch 2.11.0+cu128,
4 CPU cores and 32 GiB host RAM. Read-only data and weights, temporary
kernel cache. Function timeout 870 seconds within 15 minutes authorized
(about $1.07 GPU credits), zero application retries. Paid launch command
`MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_budget.py::sweep`.
Use the app list and logs to monitor. Each TRIAL line is a completed
video-policy trial. VIDEO lines hold video index, identifier, decode
seconds and vision seconds. Partial files cannot pass full coverage checks.

The 880 target counts only surviving visual tokens. It permits overshoot
of up to 219 tokens. Timestamps and separators are additional LM tokens.
The selection pass processes a prefix only up to the current question,
using the last delivered embedding at each position. This lets the offline
runner compute counts with a single GPU-to-CPU mask transfer per question
that has new groups. An online scheduler with transfer per group or a
deadline will have different costs.

TRIAL calls store [groups, visual tokens, physical LM tokens, milliseconds].
Answers store [question ID, groups available, physical prefix length,
next M-RoPE position, score, argmax indices for option rotations].
Run `python3 scripts/budget_report.py evals/budget-h100.json` to validate
and summarize, including 10,000 paired video bootstrap draws (seed 0).

## Results

All 160 trials passed coverage, token-count, boundary and position checks.
Repeated configurations had no choice changes across repeats. Measured
common video work was 31.32 s. All times below cover 783 seconds of
video. The last time column sums measured common work and each measured
LM pipeline including MC answering. The app ran 11m10s on 24 December
2026, then stopped with zero tasks. Estimated GPU cost $0.80 by app lifetime.

| Input | Schedule | LM appends | Prefill s | Est. total s | Score |
|---|---|---:|---:|---:|---:|
| Fresh | 1 | 783 | 51.40 | 91.06 | 92.73% |
| Omit | 1 | 783 | 51.77 | 91.45 | 91.97% |
| Fresh | 2 | 397 | 27.30 | 67.01 | 92.73% |
| Omit | 2 | 397 | 28.25 | 68.01 | 91.97% |
| Fresh | 4 | 206 | 15.54 | 55.16 | 92.73% |
| Omit | 4 | 206 | 15.16 | 54.92 | 91.97% |
| Fresh | 8 | 108 | 9.02 | 48.69 | 92.73% |
| Omit | 8 | 108 | 9.01 | 48.87 | 92.88% |
| Fresh | 16 | 62 | 7.18 | 46.96 | 91.97% |
| Omit | 16 | 62 | 6.00 | 45.73 | 91.97% |
| Omit | 880 tokens | 113 | 9.00 | 48.63 | 92.58% |
| Omit | 1,760 tokens | 65 | 6.22 | 45.87 | 91.21% |
| Omit | 3,520 tokens | 42 | 4.91 | 44.51 | 91.97% |

[Interactive chart](docs/budget.html) · [Raw data](evals/budget-h100.json)

- At fixed four, removing 46.25% of visual tokens barely changed time.
  At 880 tokens, omission took 40.6% less prefill time than fixed-four
  omission. At a similar call count, fixed-eight omission essentially
  tied 880. Budgeting alone does not explain the speedup.
- At 3,520 tokens, omission cut prefill time by 31.7% vs fresh 16 and
  reduced estimated total time on all eight videos. Estimated speedup
  1.055× (paired video bootstrap 95% interval 1.032–1.081×). Peak
  allocation 10.80 vs 10.93 GB. Relative to omitted 16, the estimated
  speedup was 1.027× (1.009–1.048×).
- Five of 129 rotated choices differed from fresh 16 despite equal mean
  scores. Thirty-three previously used questions cannot establish accuracy
  parity. These intervals do not adjust for schedule selection or
  measurement noise. A larger fixed omitted batch could close the gap.
- The largest budget combined up to 40 seconds in an append. This is
  offline throughput evidence. A live scheduler needs an ingestion
  deadline and a separate latency evaluation. Keep defaults unchanged.
