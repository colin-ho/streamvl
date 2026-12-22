# StreamVL research roadmap

How much can we reduce the GPU time and memory needed for continuous video
understanding while keeping answers accurate and responsive? Can a compact
visual representation preserve evidence for questions we haven't seen yet?

Start with a frozen Qwen3.5-4B on one RTX 5090. Process video causally, with
no access to future frames or questions. Use StreamingBench and OVO-Bench.
Keep the first experiments training-free and on one machine.

## Agreed sequence

1. **Measure tolerance to stale tokens.** Finish the [token reuse pilot](https://github.com/colin-ho/streamvl/blob/study/token-reuse/TOKEN_REUSE.md)
   on 110 development questions. Verify baseline parity. Compare cosine reuse
   against random reuse at the same rate and against the fresh 2 FPS baseline.
   Review accuracy, token age, estimated bytes and policy overhead. Keep the
   existing analysis plan. Our engineering target is at least 25% reuse with
   at most two percentage points of accuracy loss. Treat pilot comparisons
   as exploratory. Freeze a candidate before any broader evaluation and keep
   held-out splits untouched. Reuse still sends 220 positions per second
   through the language model, so this experiment alone cannot show prefill savings.
2. **Review the closest methods.** Compare temporal merging in [DyCoke](https://arxiv.org/abs/2411.15024),
   event budgets in [Ebb](https://arxiv.org/abs/2612.23948) and vision encoder
   pruning in [StreamViT-Prune](https://arxiv.org/abs/2612.05508). Identify
   what each saves, when it needs the question and whether it can operate
   causally with our cache. Select a reproducible baseline for the next test.
3. **Reduce actual work.** Test token omission or merging against full 2 FPS
   and [sampling with query-time refresh](REFRESH.md). Measure total cost,
   including selection, data movement and cache management. Check whether
   reducing the token count improves GPU time, memory or latency at comparable
   accuracy. Report current-scene and recall performance separately.
4. **Use those results to choose the next hypothesis.** If measured workload
   variation warrants it, investigate adaptive sampling, token budgets and
   memory retention under fixed resources. Consider a small learned codec
   only if evidence identifies a limitation of the best training-free approach
   and a measurable opportunity after paying encoding and decoding costs.

The [embedding redundancy study](https://github.com/colin-ho/streamvl/blob/study/vision-redundancy/REDUNDANCY.md)
motivates the pilot. Similarity alone cannot tell us which changes matter to an answer.

## Evidence and decisions

Before each experiment, name the hypothesis, baseline, evaluation split,
success criterion and what would count as inconclusive. Distinguish reproduced
methods from our own investigations. Use paired comparisons and account for
correlated questions within each video. Separate exploratory findings from
confirmation. The 1,151-question development evaluation has already been
used for refresh. Record that history when interpreting later comparisons.

Report accuracy against GPU milliseconds per video second, ingestion lag,
median and p95 first-token and completion latency, peak memory and cache
growth per minute. Track bytes per video second where relevant and distinguish
estimates from measured traffic. Test sustainable duration and stream count
when evaluating long-running systems. Compare trade-offs at matched quality.

Stay on the agreed sequence unless the user changes it or new evidence calls
an assumption into question. A new idea can wait. For a proposed change, record
the evidence, affected assumption, smallest adjustment and user decision here
before adopting it. Keep prior results and original criteria visible.

Foundation-model training, general-purpose video codec replacement, distributed
infrastructure, other modalities and speculative custom kernels are outside the
current scope. Profile a demonstrated bottleneck before considering kernel work.
