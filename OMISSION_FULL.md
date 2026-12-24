# Full development test of visual token omission

## Plan frozen before GPU execution

Test the three methods on the same 1,151 questions across 398 videos.
The earlier development sweeps and eight-video pilot overlap with this
sample. This is validation on development data. Held-out splits stay unused.
Require exact ID, time and group coverage against the 198 StreamingBench
and 953 OVO-Bench questions from c008e968. Rerun the full fresh baseline.

- Qwen3.5-4B at the pinned revision, 640×352, 2 fps. Only completed frame
  pairs. FlashAttention on the first LM append for all methods.
- Fresh, cosine omission above 0.80 against the last delivered embedding
  at each location, and random omission matching every group's omitted
  count (seed 0). Keep the first group and all timestamps and delimiters.
  Preserve original M-RoPE positions. Random also pays for the cosine
  count calculation and is a quality control.
- Append whole groups up to the first crossing of 3,520 visual tokens
  or the next question, whichever comes first. Rotate policy order.
  Decode and encode once. Charge each method the same shared wall time
  plus its measured LM pipeline. Include selection, packing, appends,
  QA and rollback. Exclude weight load, warm-up and checkpoint writes.
- Primary quality gate: lower 95% paired video-bootstrap bound for
  cosine minus fresh must exceed −2 percentage points. Selection beats
  random only if the corresponding lower bound exceeds zero. Average
  correctness across option rotations within each question, then across
  questions. Sample whole videos with replacement, 20,000 draws, seed 0.
  Report each source and current/recall separately as exploratory.
- Systems targets: remove at least 25% of visual tokens and demonstrate
  lower estimated total time than fresh (lower 95% bound on paired speedup
  above 1). Report prefill, calls, logical KV, peak allocation and timings.
  Intervals straddling a threshold are inconclusive. The test does not
  measure live latency. No retuning on these results.

## Launch record

[Detached run](https://modal.com/apps/eventual-inc/dev-colin/ap-QouewPkyRsMCdE5AE1p188)
at commit 7e50a5db7f6b7ca4da1b831f54029589fa7bdb6f, profile eventual,
environment dev-colin. The paid command was
`MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin modal run --detach --env dev-colin modal_full.py`.
Four H100 80 GB workers, each with 4 CPUs and 32 GiB host memory.
Estimated GPU credits $6–10. Each worker has a 5,400 s timeout with
zero application retries. At the planning rate, four 90-minute calls
would use about $15.40 GPU credits before CPU, storage and preemptions.
Coordinator timeout 6,800 s. Monitor every five minutes via app logs
and app list. Device-only checks require an awake, connected client.

Inputs are mounted read-only from streamvl-confirmation-v1. Results and
separate Triton caches use streamvl-omission-full-v1. Each worker warms
up, checks a short video then works from longest remaining prefix down.
Video totals are 100/100/99/99. Checkpoint paths are
`/<revision>/<worker>/<index>.json`. Validate existing files before
skipping. Verify no active worker before considering any restart.
The fresh baseline uses 16 full groups per complete append. The two
omission streams match visual counts and question boundaries per group.

After FULL COMPLETE and zero tasks, download the revision directory into
a new ignored results folder. Run
`python3 scripts/verify_full.py results/full-7e50a5d` from the repository
root to reconcile the CPU summary with individual checkpoints and the
previous question manifest. Intervals are [estimate, lower, upper].
