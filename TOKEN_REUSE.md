# How stale can visual tokens get?

How much temporal redundancy in post-merger visual embeddings can be used without hurting answers? This follows the redundancy study on `study/vision-redundancy`, which measured similarity but not its effect on answers.

This is a research harness. It does not touch the engine, saves no language-model work, and sends nothing over a network.

## Method

- Qwen3.5-4B, 2 fps, 640 × 352, 220 tokens per pair of frames ("group"), one group per second. The 110 StreamingBench development questions (40 videos). No other set is used.
- Each group is encoded once per video and shared by every policy.
- For each position, compare the fresh token with the token last **delivered** there. Above the threshold, deliver the old one again. The first group is always fresh and each video starts clean.
- Token count, order, timestamps and positions are unchanged. The language model reads one group at a time, exactly as in the baseline.
- Random control: the same number of reused tokens in every group as the matching threshold, at random positions, three fixed seeds. It keeps its own delivered state.
- Extreme control: the first group repeated for the whole video.
- Bytes: 5,120 per fresh token (raw BF16) plus a 28-byte bitmap per group after the first. Reuse and byte figures cover each video up to its last question.

Comparing with the delivered token, not the previous input, means a reused token is always within the threshold of the fresh one in direction. Age can grow, but directional error cannot build up past the threshold. Cosine ignores length, so relative L2 error is reported too.

## Analysis plan

Written before any policy was scored.

1. **Validity:** with reuse off, choices, letter scores and free-form answers must equal the recorded 2 fps run exactly.
2. **Main comparison:** each threshold minus baseline, 95% bootstrap interval over videos. "No loss beyond 2 points" needs a lower bound above -2 points. An interval that includes both -2 and 0 is inconclusive, not a pass.
3. **Does choosing by cosine matter:** each threshold minus the mean of its three random controls.
4. Current and recall questions are reported separately, as exploratory. So are the probability given to the right option and the share of single choices that change, which are more sensitive than accuracy.

Nothing is tuned on the result. Eight main intervals are reported without correction.
