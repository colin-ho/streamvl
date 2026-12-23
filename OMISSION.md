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
