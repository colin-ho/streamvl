# Does query-time refresh generalize?

Hypothesis: a slow background sampling rate loses accuracy mostly because its newest frame is old, so one fresh frame pair at question time recovers it. The idea came from five questions in the [first pilot](STREAMINGBENCH.md), so it needs testing on footage that did not suggest it.

## Strategies

Fixed before running. Weights, resolution (640 x 352), prompt and scoring are the same for all.

| Strategy | Background | At question time T |
|---|---|---|
| 2 fps | one pair per second | nothing |
| 0.5 fps | one pair every 4 s | nothing |
| 0.5 fps+refresh | the same state as 0.5 fps | append the two newest 2 fps samples before T, answer, roll back |

For whole-second questions the fresh pair is exactly the last pair the 2 fps strategy saw, with the same timestamp. If the 0.5 fps state already holds the newest 2 fps sample there is nothing newer, and refresh is skipped. The first fresh frame may repeat the last remembered one. `MemorySession.refreshed` rejects pairs that are out of order or reach the question time, and blocks changes to the memory until it is rolled back. A live system would also have to keep the two newest 2 fps frames in host memory; no GPU work is done on them until a question arrives.

## Data

| Set | Role | Questions | Videos | Download |
|---|---|---|---|---|
| StreamingBench 201-250, development | Original set, reported separately | 110 | 40 | on disk |
| StreamingBench 101-150, development | New: text, counting, summaries, spatial | 198 | 40 | 6.3 GB |
| OVO-Bench subset | New: 583 current-scene, 370 recall | 953 | 358 | 21.6 GB |

`scripts/questions.py` holds the selection rules, which use only annotations and file sizes. StreamingBench videos divisible by five stay held out. A fifth of OVO-Bench videos (225 questions, 75 videos), chosen by hashing file names, are held out the same way. Neither is downloaded or scored.

OVO-Bench spans first-person video, cooking, instructions, films and web video, indoor scans and games. "Recall" is its episodic-memory and action-sequence tasks, and "current" its six real-time tasks. For StreamingBench these mean Prior and Concurrent clue labels, a looser split, so the two are not pooled.

## Analysis plan

Written before scoring any new footage.

1. **Main test:** refresh minus 0.5 fps on OVO-Bench current-scene questions. It generalizes if the 95% interval, resampling videos, is above zero.
2. **Side effect:** refresh minus 0.5 fps on OVO-Bench recall. A lower bound under -2 points means harm is not ruled out.
3. **Is it enough:** refresh minus 2 fps on all new questions. It counts as a substitute if the lower bound is above -2 points.

StreamingBench 101-150 is a second check of 1. Task, sample-age and history-length tables are exploratory. Nothing will be tuned on these results.

## Result on the original set, 2026-12-22

This set suggested the hypothesis, so it is a check of the implementation, not evidence that refresh generalizes. Harness `c7761b9`. All 330 choices shared with the pilot (no video, 0.5 and 2 fps) and all repeated free-form answers matched it exactly, with refreshes interleaved.

| 110 questions, 40 videos | No video | 0.5 fps | 0.5 fps+refresh | 2 fps |
|---|---|---|---|---|
| All | 51.4% | 82.0% | 84.5% | 85.5% |
| Current (78) | 51.6% | 82.4% | 86.5% | 86.9% |
| Recall (32) | 50.8% | 81.2% | 79.7% | 82.0% |
| Time to first token, median / p95 | - | 18.7 / 19.1 ms | 46.7 / 47.5 ms | 18.8 / 19.1 ms |
| Response complete, median | - | 152 ms | 181 ms | 155 ms |
| Ingest per video second | - | 6.9 ms | 6.9 ms | 30.1 ms |
| Visual tokens per video second | - | 55 | 55 | 220 |
| KV growth per video minute | - | 113 MB | 113 MB | 451 MB |

Refresh minus 0.5 fps is +2.5 points (0.0 to +5.5); minus 2 fps it is -0.9 (-2.5 to +0.7). It helped 10 questions, hurt 5 and left 95 alone. Three of the questions that suggested the idea (204_5, 207_2, 216_1) supply 2.5 of the net 2.75 question-points, so nearly all of the gain is where it was expected by construction.

A refresh takes 28 ms: 8.0 vision, 18.8 language, about 1 for the rest, plus 0.15 to roll back after the answer. It adds 230 temporary tokens. Per second of video, 0.5 fps saves 23 ms of ingest, so refresh uses less total compute unless questions arrive more than about once every 1.2 s.

## Result on new footage, 2026-12-22

1,151 questions on 398 videos not used before, one pass, harness `2a28c90`. Compact per-question rows are in `evals/refresh-sb101.jsonl` and `evals/refresh-ovo.jsonl`.

| Planned test | Difference, 95% interval over videos | Verdict |
|---|---|---|
| 1. Refresh - 0.5 fps, OVO current-scene (583) | **+9.6 (+7.4 to +12.0)** | Generalizes |
| 1b. Same, StreamingBench 101-150 current (165) | +4.8 (+2.3 to +7.5) | Agrees |
| 2. Refresh - 0.5 fps, OVO recall (370) | +4.2 (+2.1 to +6.4) | No harm found |
| 3. Refresh - 2 fps, all new (1,151) | -2.9 (-4.3 to -1.6) | **Not a substitute**: lower bound is under -2 |

| Accuracy | No video | 0.5 fps | 0.5 fps+refresh | 2 fps |
|---|---|---|---|---|
| OVO-Bench (953) | 38.0% | 63.3% | 70.8% | 74.1% |
| OVO current / recall | 35.1 / 42.5% | 65.3 / 60.2% | 74.9 / 64.4% | 77.9 / 68.2% |
| StreamingBench 101-150 (198) | 58.0% | 87.5% | 91.7% | 92.8% |
| Both (1,151) | 41.4% | 67.5% | 74.4% | 77.3% |

Refresh recovers 6.9 of the 9.9 points between 0.5 and 2 fps, about 70%. It helped 194 questions, hurt 52 and left 905 alone.

Exploratory, by OVO task (refresh - 0.5 fps): text +14.6, action +12.5, spatial +10.9, object +10.6, attribute +4.7, episodic memory +4.5, action sequence +3.5 (-0.1 to +7.3), future prediction +0.9 (-2.9 to +4.2). The gain is larger when the newest 0.5 fps sample is over 2 s old (+10.0 to +12.6) than under 1 s (+3.0).

| Cost, OVO run | 0.5 fps | 0.5 fps+refresh | 2 fps |
|---|---|---|---|
| Time to first token, median / p95 | 19.3 / 19.9 ms | 48.2 / 53.9 ms | 19.5 / 21.8 ms |
| Response complete, median / p95 | 89 / 192 ms | 118 / 219 ms | 89 / 195 ms |
| Ingest per video second | 7.3 ms | 7.3 ms | 35.4 ms |
| Visual tokens per video second | 55 | 55 | 220 |
| KV growth per video minute | 113 MB | 113 MB | 451 MB |
| Largest KV cache | 1.88 GB | 1.88 GB | 7.51 GB |

A refresh adds about 29 ms and 230 temporary tokens per question. 2 fps adds 28 ms per second of video, so refresh does less total work unless questions arrive more than about once a second.

## Limits of this result

- Refresh adds newer frames and one more pair together. The sample-age trend favours freshness, but this does not separate them.
- 91 OVO questions are on scans stored at 1 frame/s. Refresh gained 2.1 points there (-0.3 to +5.2), against 8.1 (+6.3 to +9.9) on the rest.
- No-video accuracy is well above chance, so many questions are partly guessable.
- StreamingBench timings overlapped light CPU work on the same machine. Use the OVO timings.
- One pass, one model, one resolution, multiple choice only. Many OVO tasks and all files over 500 MB are not covered. Answer keys were not audited beyond the exclusion rules above.
- Held-out splits remain unscored.

## Reproduce

```sh
mkdir -p data/ovo && curl -fL https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json -o data/ovo/ovo_bench_new.json
uv run scripts/fetch_videos.py sb101
uv run scripts/fetch_videos.py ovo
for s in sb201 sb101 ovo; do uv run scripts/refresh_eval.py $s --out results/refresh-$s.jsonl; done
python3 scripts/refresh_eval.py --summarize results/refresh-sb101.jsonl results/refresh-ovo.jsonl
```

Runs append one video at a time and resume where they stopped. OVO-Bench is CC BY-NC-SA 4.0, so its videos and question text stay out of this repo.

## Limits noted before running

- Neither benchmark labels how long an event stays visible, so short-lived events are only covered indirectly, by sample age and by the action and counting tasks.
- OVO-Bench's repetition, step and wait-for-evidence tasks need different scoring and are not used. Its hallucination task is left out because its key is always "Unable to answer".
- Two OVO-Bench questions are asked after their video ends and were dropped after downloading, before scoring. 91 more are on OpenEQA scans stored at 1 frame/s, where the two frames of a refresh pair can be the same image.
- Dropping files over 500 MB removes 54 questions, mostly long game videos.
- Refresh changes two things at once: newer frames, and one more pair. This comparison cannot separate them.

## Accuracy-only evaluation

For 2 FPS multiple-choice accuracy without free-form generation, use a separate
output file per dataset. For example, run

```sh
uv run python scripts/refresh_eval.py sb101 --mc-only --out results/mc-sb101.jsonl
```

This retains causal frame sampling, language state updates, the full set of
answer rotations, raw letter logits, selected answers and scores. It skips
the three throwaway generation warm-ups per video and the free-form answer
per question. Use the original mode for TTFT, decode timing or free-form
answer comparisons. The existing four reuse policies already skip generation.

To compare both paths, use a GPU with the development data staged and run
`uv run python scripts/mc_check.py`. The script warms up outside the timed
region, then evaluates the first two sorted videos from each dataset with
both paths. It alternates order by dataset. Each measurement includes model
initialization, decoding the input video and writing results. It fails if
the question IDs, raw logits, chosen answers, correctness, scores, pair counts
or history lengths change. The timings are a small smoke test, not a projection
for all 398 videos.

### H100 smoke test, 2026-12-23

Revision `3b3dbee`, one H100 80 GB, a single trial per mode per set.
Both paths matched exactly on every comparison field across 19 questions.

| First two videos per set | Questions | Full 2 fps | Accuracy only |
|---|---:|---:|---:|
| StreamingBench 101 | 10 | 73.47 s | 66.32 s |
| OVO-Bench | 9 | 126.71 s | 97.51 s |
| Combined (before rounding) | 19 | 200.19 s | 163.83 s |

Elapsed time fell 18.2% (1.22× throughput). The full confirmation policies
already use multiple-choice scoring without free-form generation. These
measurements apply to the 2 FPS reference path only. Keep generation enabled
for the separate free-form parity check.

## Experimental bounded prefill

Use `uv run python scripts/refresh_eval.py sb101 --mc-only --chunk-size 4 --out results/sb101-c4.jsonl`.
Keep each chunk size in its own file. Default 1 retains the original evaluation
path. Encode frame pairs individually, append at most the specified number of
unseen pairs per language forward pass, and stop at the last complete pair
before each question. Repeated timestamps require no video updates.

H100 measurements on 2026-12-23, benchmark revision 40035f4. The isolated
test (`modal run --detach --env dev-colin modal_prefill_check.py::check`)
used identical precomputed visual features for all sizes. Three prefixes
cover 317 groups and 12 questions with four option rotations each. Each size
was warmed up with an absolute position trace and timed twice in reverse
orders. All positions, sequence lengths and timestamps matched exactly.
The table sums per-clip mean prefill wall time, including synchronization
after each append, excluding vision, video decode and question scoring.
Peak is the largest PyTorch allocation across trials including cached features.

| Max groups | Calls | Seconds | Speedup | Peak GB | Changed choices / 48 | Max absolute logit change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 317 | 20.57 | 1.00× | 11.70 | 0 | 0 |
| 4 | 82 | 5.63 | 3.65× | 11.73 | 0 | 0.125 |
| 8 | 43 | 3.44 | 5.97× | 11.81 | 1 | 0.25 |
| 16 | 25 | 3.05 | 6.74× | 12.06 | 2 | 0.25 |

[Raw trials](evals/prefill-h100.jsonl). Changed choices measure disagreement,
not necessarily degradation. Every batched configuration changed raw logits.
Use size 1 for strict parity. Validate on more videos before using larger
chunks for reported accuracy. These times do not measure end-to-end speed.
