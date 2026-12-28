# How stale can visual tokens get?

How much temporal redundancy in post-merger visual embeddings can be used without hurting answers? This follows the redundancy study on `study/vision-redundancy`, which measured similarity but not its effect on answers.

This is a research harness. It does not touch the engine, saves no language-model work, and sends nothing over a network.

To reproduce this historical pilot, use single-group prefill as shown below.
New accuracy runs use [four groups](batched-prefill.md) by default.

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

## Results, 2026-12-22

Harness `a600b93`. With reuse off, choices, letter scores and free-form answers matched the recorded 2 fps run on all 110 questions. Open [report.html](../../evals/token-reuse/report.html) for charts, token ages and per-question scores.

| Policy | Correct | vs baseline, 95% interval | Tokens reused | MB per second | Relative L2 |
|---|---|---|---|---|---|
| Baseline | 85.5% | - | 0% | 1.126 | 0 |
| Cosine 0.99 | 85.7% | +0.2 (0.0 to +0.7) | 11.0% | 1.003 | 0.03 |
| Cosine 0.95 | 85.5% | 0.0 (-0.7 to +0.6) | 25.4% | 0.840 | 0.11 |
| Cosine 0.90 | 85.2% | -0.2 (-1.0 to +0.5) | 35.8% | 0.723 | 0.20 |
| Cosine 0.80 | 84.5% | -0.9 (-1.96 to 0.0) | 51.1% | 0.551 | 0.35 |
| Random, matched to 0.80 | 85.5% | 0.0 (-1.5 to +1.5) | 51.1% | 0.551 | 0.53 |
| First group only | 60.2% | -25.2 (-35.0 to -15.3) | 99.4% | 0.007 | 1.08 |

1. All four thresholds rule out a loss beyond 2 points. 0.80 does so only just, and lowers the probability given to the right option by 0.8 points (0.1 to 1.5).
2. **Cosine never beat random reuse at the same rate.** The differences were +0.2, +0.1, 0.0 and -0.9 points, all with intervals that include zero.
3. Reuse varies by video: 22% to 70% at 0.80.
4. The policy costs 0.04 ms per group, or 0.10 ms if fresh tokens and the bitmap are also copied to the CPU.
5. Added after seeing the results: plain 1 fps sends 0.563 MB per second and scored 82.5%. Cosine 0.80 is 2.0 points higher (-0.2 to +4.6), which is not conclusive.

## Limits

- Reuse saves neither vision nor language-model work here. Only estimated bytes fall, and the source H.264 files are a median 43 KB per second.
- These questions may rarely depend on one small detail at one moment, so scattered staleness may be under-tested. Accuracy moved on 6 questions at 0.80.
- Random matches the number of tokens reused per group, not their age. Its longest stale stretch was 43 s, against 211 s for cosine.
- One model, resolution and pass, with no correction for multiple comparisons.

## Recommendation

Do not build a cosine codec yet. Confirm on the 1,151 independent questions with choices fixed in advance: cosine 0.90 and 0.80, random matched to 0.80, and a control that delivers every second group whole and repeats it once. If cosine cannot beat both controls there, drop token selection and return to sampling and refresh. At the speed measured here this takes about 42 minutes per policy, or 2.8 hours.

## Confirmation plan

Written before scoring any reuse policy on the independent questions: OVO-Bench (953 questions, 358 videos) and StreamingBench 101-150 (198 questions, 40 videos). Held-out splits stay unused.

Policies, all fixed now: cosine 0.90, cosine 0.80, random matched to 0.80 (seed 0), and every second group delivered whole then repeated once. The baseline is the recorded 2 fps run of the same questions. A sample of videos from each set must reproduce it exactly with reuse off.

1. **Is the loss small?** Cosine 0.90 and 0.80 minus baseline on all 1,151 questions. Passes if the lower 95% bound, over videos, is above -2 points.
2. **Is choosing tokens worth it?** Cosine 0.80 minus random, and cosine 0.80 minus every second group. Token selection is worth pursuing only if **both** intervals are above zero.
3. If either interval in 2 is not above zero, the recommendation is to stop work on token selection.

Random matches cosine 0.80 exactly in tokens reused. The every-second-group control reuses about 50% whatever cosine does, so if cosine reuses a clearly different share on this footage, that comparison is not byte-matched and will be reported as such. Each set, current and recall, and tasks are reported as exploratory.

## Reproduce

Needs the development videos in `data/sb` (see [STREAMINGBENCH.md](streamingbench.md)). About 50 minutes on an RTX 5090. Two shards ran at once, which was no faster.

```sh
uv run scripts/token_reuse.py --prefill-groups 1 --out results/token-reuse.jsonl
uv run scripts/token_reuse.py --prefill-groups 1 --out results/token-reuse.jsonl --validate evals/refresh-sb201.jsonl
uv run scripts/token_reuse.py --overhead evals/token-reuse/overhead.json
uv run scripts/token_reuse_report.py evals/token-reuse/results.jsonl --overhead evals/token-reuse/overhead.json \
  --rates evals/streamingbench-dev201.jsonl --text evals/token-reuse/text.json --out evals/token-reuse
```

### H100 confirmation amendment (before any confirmation policy was scored)

On the first two sb101 videos all 40 choices agreed across the RTX 5090
and H100, but all ten questions had differences in raw logits. The compact
reference files also lack generated answer text. Keep the old results for
historical comparison. On Modal use the original refresh harness in 2 fps
only mode to produce an independent reference on the same H100. Require
exact equality of choices, logits, generated text and scores with reuse
disabled on the first two sorted videos from each dataset before running
the full H100 baseline and the four unchanged policies. Keep the same
questions, controls, bootstrap and decision thresholds.
