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
