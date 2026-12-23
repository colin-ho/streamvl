# Four-group prefill in the offline evaluator

New offline accuracy runs default to four groups in both
`scripts/token_reuse.py` and `scripts/refresh_eval.py --mc-only`.
Use `--prefill-groups 1` on both for the reference implementation.
Always use separate output files per setting. Generation and latency
measurements still use one group. Unmarked historical rows count as
single-group. The original sharded confirmation and stage profile are
pinned to one group.

For a fresh paired development run with cached data, these commands work.

```sh
uv run scripts/refresh_eval.py sb101 --mc-only --out results/ref4.jsonl
uv run scripts/token_reuse.py sb101 --policies confirm --out results/policies4.jsonl
```

The Modal confirmation launcher checks exact choice logits and scores
between the fresh reference and reuse-off path on two videos per source
before proceeding.

Each append includes up to four groups already available at
the next question. For example, questions at 6 and 11 seconds get appends
of 4 + 2, then 4 + 1. Two questions at the same instant share the same
video state. The model never sees a future group. The vision encoder still
processes one group at a time.

## Measurement

[Detached run](https://modal.com/apps/eventual-inc/dev-colin/ap-toNHg705kseProYuMcikkm)
at 7befdcf on one NVIDIA H100 80GB HBM3, 4 CPUs, 32 GiB host memory.
Modal profile eventual in dev-colin. Authorized up to 15 minutes (about
$1.07 GPU credits), 870 s function timeout, no application retries. Active
confirmation data mounted read-only. Monitor via app logs and app list.
No automatic resubmission. The Modal function returns the JSON report
and logs one BATCH_RESULT per finished block. Temporary outputs are
discarded on exit. A partial block is insufficient for the comparison.

- From the repository root, the paid launch command was
  `MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_batch.py::benchmark`.
- The 9 development videos in `scripts/batch_eval.py` were selected by
  source, duration and question count within the time budget. Three come
  from StreamingBench and six from OVO-Bench. They exclude the three
  videos used for the earlier profile. Warm-up on the first question
  of StreamingBench 101 is separate for each size.
- Each block uses identical inputs twice. The first block runs 1 then 4,
  the second 4 then 1. Each pass includes decoding, vision encoding, all
  four confirmation policies, scoring and temporary JSONL writes.
  Start and end barriers count completed GPU work. Model load, warm-up,
  remote storage commits and report generation are excluded.
- Speedup divides total single-group seconds by total four-group seconds.
  Peak memory is the maximum PyTorch CUDA allocation across each size's
  two passes. Reserved memory is reported separately. Neither measures
  the whole device.
- Choice agreement compares argmax letters under identical option orders,
  including wrong-to-wrong changes. Accuracy averages each question's
  fraction correct across rotations, then averages across questions and
  policies. Repeated choices on the same video are correlated. This is
  an engineering check, not evidence of statistical equivalence.
- Offline throughput does not measure live ingestion delay. One pass per
  condition per block leaves timing sensitive to load and caches.

## Results

Run `python3 scripts/batch_report.py evals/batch-h100.json` to summarize
the two recorded blocks. Twelve CPU tests passed across batching, reporting,
stage accounting, recovery and sharding.

| Metric | One group | Up to four groups |
|---|---:|---:|
| Block A, 17 questions | 165.14 s | 72.14 s |
| Block B, 23 questions | 169.21 s | 77.76 s |
| Total | 334.35 s | 149.91 s |
| Peak allocated | 14.707 GB | 14.729 GB |
| Peak reserved | 15.867 GB | 15.867 GB |
| Mean score | 93.72% | 94.19% |

The evaluator ran 2.23× faster. Peak allocation grew by 21.5 MB.
625/628 rotated choices matched. Mean absolute logit difference was
0.0471 across 2,500 logits, with a maximum of 0.375. Two of 160
question-policy scores changed. Both increased. The other choice
change left the score unchanged. All changes occurred on OVO-Bench
questions ovo_225 and ovo_247. The JSON records the affected policies,
zero-based rotations and scores. The sample does not establish an
accuracy gain. Keep one group as the reference for close comparisons
and use four for exploratory sweeps with consistent settings.

The app stopped with zero tasks after 10m28s, about $0.75 of GPU credits
using app lifetime at the planning rate. No retries. Confirmation workers
remained active on the original evaluator.
