# Confirmation evaluator profile

This experiment uses the same single-group prefill, four reuse policies and
multiple-choice scoring as the confirmation. The two optimization branches
are excluded. Each video is encoded once, then its language history is built
four times. The profile reads the cached development data via a read-only
mount and writes only to a temporary directory. It cannot resume or overwrite
a confirmation shard.

## Run record

- [Modal app](https://modal.com/apps/eventual-inc/dev-colin/ap-fi47hlrax3eCbGTYCE9vcb)
  at commit 96b8339, profile eventual, environment dev-colin.
- One H100, 4 CPUs, 32 GiB host memory. Function timeout 870 s, no application
  retries. Authorized for 15 minutes, about $1.07 GPU credits at the planning
  rate. Monitor via detached logs and app list. If interrupted, check status
  before considering another run. No partial sample counts as a result.
- From the repo root, the launch command was
  `MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_profile.py::profile`.
  This starts a paid job. The returned JSON is also printed after STAGE_REPORT.
- Run `python3 -m unittest tests.test_stage_timer` locally to test accounting.

## Interpretation

Warm up on the first 16 seconds of StreamingBench 101. Then run the same
three videos twice, first without stage timers and then with them. The
engine stays loaded. Require byte-identical JSONL including logits and
diagnostics. The outer elapsed time includes decoder pool setup and
teardown. It excludes model load, warm-up and Modal startup. No volume
commits are timed. Host cache warmth and compilation can differ between
passes, so the difference cannot isolate instrumentation overhead.

The decoder processes run concurrently. Only time spent waiting for
frames counts toward decode_wait. Worker durations include NumPy writes
and are reported separately. The transfer measurement covers moving
preprocessed vision inputs to CUDA and waiting for completion. Transfers
internal to other stages stay with those stages.

Prefill is prefill_host plus prefill_drain. The former measures wall time
inside the append loop, including Python, kernel launches, GPU execution
that overlaps the host and any implicit waits. The latter is time waiting
for outstanding GPU work at the question boundary. Synchronization at stage
boundaries can perturb overlap. A small drain cannot establish low GPU
utilization. Separating CPU and GPU work within a stage requires a trace.

## H100 result

Run `python3 scripts/profile_report.py evals/stage-h100.json` for the full
breakdown. Across 512 groups, 14 questions and four policies, all saved
outputs matched byte for byte. The control took 121.17 s and the timed
pass took 116.94 s. Warm-up took 96.37 s. The app stopped with zero tasks
after six minutes, about $0.43 of GPU time using the app lifetime as an
estimate. No retries.

| Stage | Seconds | Wall time |
|---|---:|---:|
| Language prefill including final waits | 89.51 | 76.54% |
| Waiting for decoded frames | 10.55 | 9.02% |
| Question answering | 9.75 | 8.33% |
| Vision encoder | 5.42 | 4.63% |
| Preprocessing | 0.61 | 0.52% |
| Vision input transfer | 0.27 | 0.23% |
| Reuse policy | 0.12 | 0.11% |
| Remaining work | 0.73 | 0.62% |

The first video accounted for essentially all decoder wait. The next two
waits were each under 0.1 ms. The sample overweights initial startup
relative to a long shard. Prefill took 73–84% on individual videos.
Test four-group prefill end to end next, with a separate accuracy comparison
before changing any defaults. This sample cannot establish GPU bandwidth
saturation, accuracy parity for batching, or full-suite speedup.
