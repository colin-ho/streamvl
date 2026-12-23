# Causal visual omission pilot

Before running, freeze a training-free test of whether the existing 0.80
cosine reuse decision also works when the LM never receives redundant
positions. This is our own ablation. Compare fresh, dense reuse, omission,
and random omission (same count in every group, seed 0). Same Qwen3.5-4B,
640 × 352, 2 fps, 220 positions per frame pair, up to four groups per append.
Never cross question boundaries. Keep timestamps and delimiters even if
all 220 positions are skipped. Preserve dense M-RoPE coordinates and
advance, but store only surviving tokens. No changes to live inference.

Use four StreamingBench development prefixes (101,102,103,122 through
115 s) and four OVO development prefixes (AutoEvalMetaData 101 and 111,
OpenEQA 017 and Ego4D 15929976 through 119 s). These clips have been
used in prior evaluations. No held-out data. Rotate policy order across
videos. Require exact fresh vs keep-all logits before timing.

For each policy time sequential video decode through the last multiple-choice
answer including vision, selection, packing and rollback. Exclude model load,
warm-up and disk writes. No decode overlap or shared visual cache across
policies. Prefill wall time includes selection and packing. Report logical
KV bytes at the final question separately from peak CUDA allocated bytes.
Use mean question accuracy across rotated options. Bootstrap whole videos
in pairs for uncertainty. This is a small engineering pilot.

Target at least 25% fewer visual tokens, at most 2 percentage points lost
vs fresh and lower total wall time. If all three point estimates pass,
consider a broader paired test. Overlapping uncertainty bounds are
inconclusive for confirmation. If the point estimates miss, inspect the
failure before expanding. Do not infer a live latency benefit.

## Run record

[Detached Modal pilot](https://modal.com/apps/eventual-inc/dev-colin/ap-IlP5eJ1hrJkQcQLF39xFYi)
at b8c0791, profile eventual, environment dev-colin. One H100 80GB,
4 CPUs and 32 GiB host RAM, read-only inputs. Authorized for 15 minutes
(about $1.07 GPU credits), 870 s function timeout, no application retries.
The paid launch command was
`MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_omit.py::pilot`.
Check app logs and task counts. Each completed video writes four OMISSION
JSON records to the detached log. Partial sets cannot pass the report checks.

Dense vs keep-all logits, cache bytes, prefix lengths and next positions
matched on the first question of 101. A separate two-group test checked
surviving embeddings and coordinates including a fully omitted group.
Every stream checks the final physical length difference and every
question checks its next position. The random control computes cosine
counts too, then samples exactly the same count per group. Treat it as
a quality control. Its cost includes selecting the budget.

Timing limitations include one pass per policy, short prefixes, and
variable sparse shapes. The two sparse paths share identical shapes and
cosine omission runs before random on six videos, so first-use costs may
be unequal. The pilot cannot isolate compilation, packing, memory traffic
or kernel dispatch. Timing includes per-chunk synchronization. KV size
means live key and value tensor bytes, excluding unused capacity and
fixed recurrent state. Peak allocation includes weights and workspace.

## Results

Run `python3 scripts/omit_report.py evals/omission-h100.jsonl`. All 32 passes
completed on 783 seconds of video, 33 questions. The app stopped at 21:54:12
Singapore time on 23 December 2026 after 6m03s with zero tasks and no
retries. Estimated GPU cost $0.43 using app lifetime at the planning rate.

| Method | Visual tokens | Accuracy | Prefill s | Total s | KV MB/video min | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 172,260 | 91.97% | 14.64 | 49.43 | 450.3 | 10.39 |
| Reuse 0.80 | 172,260 | 92.73% | 14.54 | 49.61 | 450.3 | 10.40 |
| Omit 0.80 | 92,594 | 92.88% | 18.87 | 53.91 | 250.2 | 10.37 |
| Random omission | 92,594 | 90.45% | 15.98 | 51.31 | 250.2 | 10.37 |

Omission removed 46.25% of visual tokens and 44.43% of live KV bytes.
Peak allocated memory barely moved. Accuracy changed by +0.91 points vs
fresh (paired 95% video bootstrap interval −1.40 to +5.00), +0.15 vs
dense reuse (0.00 to +0.37) and +2.42 vs random (−1.40 to +10.00).
Current-scene accuracy went from 92% to 94% on 25 questions. Recall went
from 91.88% to 89.38% on eight. All 12 StreamingBench questions were
perfect under every method. These eight videos give limited evidence.

The speed criterion failed. Fresh time divided by omission time was
0.917× (95% interval 0.860 to 0.976). The first sparse prefill was slower
than the second on all eight videos, whichever method ran first. Summed
prefill times were 21.23 s first vs 13.62 s second. This exploratory
comparison mixes policies. It cannot predict warmed cosine throughput.
Before expanding, repeat identical prefixes and masks on the same worker,
counterbalancing fresh and sparse passes and separating cold from warm
timings. Keep the original end-to-end costs visible.
