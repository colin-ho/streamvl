# First-use cost of sparse prefill

[Original pilot](OMISSION.md) showed slower prefill for the first sparse
policy on all eight videos. This follow-up tests whether the delay
moves with the schedule of token counts and whether Triton auto-tuning
accounts for it. It uses the same eight development prefixes. The
accuracy benchmark and the serving path are unchanged.

## Method

- Warm the model on 16 seconds. For each video, run dense, first sparse,
  identical sparse again, then different omitted positions with identical
  counts. Alternate which sparse method goes first across videos.
  Each trial starts a fresh language state, clears unused CUDA allocator
  blocks, decodes the video and computes fresh vision embeddings.
- Measure wall time per LM append. Synchronize immediately before and
  after the LM call. Packing includes position generation, masking,
  tensor transfers and waiting for outstanding selection kernels.
  Selection dispatch and bookkeeping are in the remaining prefill time.
- Within each active append, measure Triton's configuration benchmarks
  using Autotuner._bench. This time is nested in LM or packing time and
  may include compilation and synchronization. On videos 1 and 4
  (zero-based) collect cProfile for both first and same. Exclude those
  pairs from the main first vs repeat times.
- On videos 0, 2, 3, 5, 7, if new tuning decisions appeared, remove just
  the new in-process entries for those tuners and repeat the first method.
  Preserve the compiled code. A delay that returns along with benchmark
  calls implicates configuration search. If timing changes without
  benchmarks, inspect the profiles for another explanation.
- Finally compare warmed fresh and warmed cosine omission on all eight
  videos, alternating order. These are repeated inputs with extra timing
  barriers and do not estimate latency for unseen live traffic.

## Reproduction

Run [ap-HCpM2OCHSdMyABpOqYhSTO](https://modal.com/apps/eventual-inc/dev-colin/ap-HCpM2OCHSdMyABpOqYhSTO)
at 18c8a9a. One H100, 4 CPUs, 32 GiB host RAM. Authorized 15 minutes
(about $1.07 GPU credits), 870 s function timeout, zero application
retries. Read-only input mount and temporary Triton cache. Detached
launch via `MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_trace.py::trace`.
Check app list and logs before considering a restart. CHUNKS and TRACE
lines record timings per pass. Parse with scripts.trace_report.records.

## Backend follow-up

The first append routes through the Transformers SDPA wrapper in
`streamvl/attention.py`. Later multi-token appends use a lower-right
causal bias to attend over cached history. Distinguish this path change
from general variation in sparse lengths. A backend probe can time the
same wrapper with synthetic BF16 Q, K, V, the model's actual head counts
and head dimension, and a 4,096-entry KV buffer. Alternate default
dispatch and forced FlashAttention on new prefix sizes, check the actual
operator with the CPU profiler, then test nonempty history. This isolates
the attention operation. It does not measure model quality or prove
end-to-end speedup. Use a separate approved allocation for this probe.

## Findings

Run `python3 scripts/trace_report.py evals/omit-trace-h100.jsonl`.
The H100 completed 48 passes in 6m39s on 23 December 2026. Modal
reported zero tasks, no retries. Approximate GPU cost $0.47 at the
planning rate. Repeated runs of each policy reproduced the same logits.

| Video | First chunk tokens including text | First LM call ms | Exact replay ms |
|---|---:|---:|---:|
| 101 (warm-up prefix) | 643 | 54 | 58 |
| 102 (profiled) | 625 | 1,163 | 167 |
| 103 | 621 | 935 | 52 |
| 122 | 590 | 1,075 | 56 |
| OVO 101 (profiled) | 731 | 998 | 74 |
| OVO 111 | 731 | 142 | 49 |
| OpenEQA | 777 | 823 | 66 |
| Ego4D | 839 | 837 | 89 |

On the six videos without cProfile, the total prefill gap was 3.804 s
(13.569 s first vs 9.765 s repeat). Of that, 3.495 s (92%) was in the
first LM call of each video. Different positions with identical counts
also ran quickly (9.589 s total). Packing took 416 ms first and 481 ms
on replay. No Triton configuration benchmarks ran during measured
appends, so no tuning entries were evicted. The two profiled passes
recorded 1,067 and 880 ms of host self time in scaled dot product
attention and no Triton compile calls. No later chunk exceeded 115 ms
in the eight first sparse passes despite many new lengths.

The evidence points to shape-dependent first-use work inside the
empty-history attention path. The profiler does not by itself identify
the native backend or distinguish plan construction from compilation.
The 643-token shape was warmed beforehand and the 731-token shape
recurred across videos. Each time model state was newly constructed.

Across eight warmed videos, fresh vs cosine omission prefill took
12.698 vs 12.504 s, total 40.513 vs 40.911 s. Omission won on four
videos and lost on four. Removing startup cost alone is unlikely to
produce a meaningful end-to-end win at these lengths.
