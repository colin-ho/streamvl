# Real-video sampling pilot

Use the [StreamingBench visual track](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/main) to compare sampling policies on the same questions. This is a StreamVL diagnostic subset with a custom prompt and rotated options. Do not compare these scores to the official leaderboard.

## First GPU run

Keep the existing engine and kitchen evaluation unchanged. From the repo root, get the annotations and validate the plan without model weights or video.

```sh
mkdir -p data/sb
curl -fL 'https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/StreamingBench/Real_Time_Visual_Understanding.csv' -o data/sb/questions.csv
python3 scripts/streamingbench.py data/sb/questions.csv
```

The script checks the exact CSV digest. When ready for the 2.23 GB video download, use the project environment.

```sh
uv run hf download mjuicem/StreamingBench --repo-type dataset 'Real-Time Visual Understanding_201-250.zip' --local-dir data/sb
unzip -n 'data/sb/Real-Time Visual Understanding_201-250.zip' -d data/sb/videos
```

The archive holds `sample_<id>/video.mp4`, so IDs map directly. Map the actual video IDs to paths in data/sb/map.json. Start with one entry such as `{"201":"data/sb/videos/actual-filename.mp4"}` and verify sample 201 visually against its questions. Then run one video at 2 FPS.

```sh
uv run scripts/streamingbench.py data/sb/questions.csv --map data/sb/map.json --smoke --rates 2 --out results/smoke201.jsonl
```

Check timestamps, answers and peak allocation. After filling in the development mapping, run all six rates. Use a new output name on each run. The source path mapping, videos and results stay local.

```sh
uv run scripts/streamingbench.py data/sb/questions.csv --map data/sb/map.json --out results/dev201.jsonl
```

## Protocol

- Keep only questions asked after 4 and through 240 seconds. The slowest rate needs samples at 0 and 4 seconds to complete one pair. At 8 FPS, 240 seconds gives 960 groups or 211,200 visual tokens before formatting, within the tested context budget.
- Only consume complete pairs with both sample times strictly before the question. Replay each video once per rate in chronological order. Use full incremental language history and keep just the newest pair of vision embeddings. No resets or backfilling. Each question uses a temporary branch. The clock distinguishes question time from the newest pair midpoint.
- Default development split covers 110 questions on 40 videos. Keep IDs divisible by five for final evaluation only (25 questions on 10 videos, --split heldout). Check for duplicate footage before treating videos as independent. Report by task and Prior/Concurrent clue type. Rotations are repeated views of one question. Pair results by question ID, and bootstrap by video when estimating uncertainty.
- Each video is decoded once at the fastest rate and slower rates take exact subsets, so pixels match across rates. Every question is also asked with no video (`fps` 0), then once open-ended to time the answer. Untimed warm-up precedes each video.
- Output includes scores, choices, grid timestamps, token counts, cumulative synchronized ingest stage times and peak GPU allocation. Subtract last_sample_grid_s from time for sample-grid age. Actual source frames can be older. These runs are unpaced, excluding video decode from stage timings. Use scripts/realtime.py separately for queueing and end-to-end latency. TTFT and step times come from the open-ended answer, not from multiple-choice scoring.
- The first shard leans toward causal and prospective reasoning. For a second run, use --first 101 with the 101–150 archive (8.22 GB). The same filter covers 114 questions on 49 videos across both splits and includes more text and counting. Shards 1 and 301 are also supported.
- Prior/Concurrent labels describe clue timing. They do not measure event duration. Keep the kitchen test for long-delay recall. For short-event misses, annotate visible intervals on a development subset and separate missed observations from wrong answers when evidence was present.

## Development results, 2026-12-22

40 videos, 110 questions, RTX 5090, harness `c126e56`. The engine is the unmodified language-memory engine ("V3": vision cache plus incremental language state), as on `main` at `3b3c3fe`. The held-out split has not been scored. Per-question rows are in `evals/streamingbench-dev201.jsonl`; reprint the full report with

```sh
python3 scripts/streamingbench.py - --summarize evals/streamingbench-dev201.jsonl
```

| Accuracy | n | No video | 0.25 fps | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|
| **All** | 110 | 51.4% | 68.9% | 82.0% | 82.5% | 85.5% | 86.6% | 84.5% |
| Concurrent clue | 78 | 51.6% | 71.5% | 82.4% | 82.7% | 86.9% | 89.4% | 87.2% |
| Prior clue | 32 | 50.8% | 62.5% | 81.2% | 82.0% | 82.0% | 79.7% | 78.1% |
| Prospective reasoning | 38 | 44.1% | 59.9% | 78.9% | 79.6% | 81.6% | 84.9% | 83.6% |
| Causal reasoning | 37 | 63.5% | 83.1% | 83.8% | 83.1% | 84.5% | 87.2% | 85.8% |
| Event understanding | 15 | 46.7% | 56.7% | 75.0% | 80.0% | 88.3% | 80.0% | 76.7% |
| Attribute perception | 6 | 29.2% | 87.5% | 95.8% | 100% | 100% | 100% | 100% |
| Action perception | 5 | 65.0% | 70.0% | 85.0% | 85.0% | 90.0% | 90.0% | 90.0% |
| Counting | 3 | 33.3% | 41.7% | 66.7% | 58.3% | 66.7% | 75.0% | 50.0% |
| Spatial understanding | 3 | 50.0% | 91.7% | 100% | 91.7% | 100% | 100% | 100% |
| Object perception | 2 | 87.5% | 50.0% | 100% | 100% | 100% | 100% | 100% |
| Text-rich understanding | 1 | 0% | 0% | 100% | 100% | 100% | 100% | 100% |

Paired difference from 2 fps in points, 95% bootstrap over videos, not corrected for multiple comparisons:

| 0.25 fps | 0.5 | 1 | 4 | 8 |
|---|---|---|---|---|
| -16.6 (-22.7 to -10.5) | -3.4 (-6.3 to -0.5) | -3.0 (-5.9 to -0.5) | +1.1 (-1.8 to +4.1) | -0.9 (-4.2 to +2.3) |

| Cost | 0.25 fps | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| Visual tokens per video second | 27 | 55 | 110 | 220 | 440 | 880 |
| Ingest per video second, ms | 3.5 | 7.0 | 14.4 | 30.4 | 67.5 | 162.9 |
| Language prefill per pair, ms | 19.1 | 19.2 | 19.8 | 21.4 | 24.8 | 31.7 |
| KV growth per video minute, MB | 56 | 113 | 225 | 451 | 902 | 1,804 |
| Largest history, tokens | 6,660 | 13,316 | 26,399 | 53,024 | 106,044 | 212,084 |
| Peak GPU during ingest, GB | 9.6 | 10.0 | 10.8 | 12.4 | 15.7 | 22.1 |
| TTFT p50 / p95, ms | 19.3 / 19.6 | 19.3 / 19.7 | 19.3 / 19.6 | 19.4 / 19.8 | 19.5 / 20.1 | 19.9 / 22.1 |
| Generation step p50 / p95, ms | 11.5 / 11.8 | 11.5 / 11.7 | 11.5 / 11.8 | 11.5 / 11.8 | 11.6 / 11.9 | 11.9 / 13.5 |

Ingest is preprocessing, transfer, vision and language, and excludes decoding (5.6 ms per video second, including resizing for 8 fps). Vision costs 8.1 ms per pair at every rate. The linear-attention state is a fixed 52 MB. Latency has one sample per question (110 per rate, unloaded GPU).

Accuracy rises steeply from 0.25 to 0.5 fps, then little. 0.5 fps gives up about 3 points to 2 fps for a quarter of the tokens. No gain above 2 fps is detectable here, while 8 fps costs 5.4 times the ingest of 2 fps.

### Why rates disagree

`scripts/sampling_report.py` rebuilds the frames each rate saw for the 12 questions with the largest differences, and writes a local HTML report. It uses recorded results and does no inference. Judgements are in `evals/sampling_notes.json`.

```sh
uv run scripts/sampling_report.py results/dev201.jsonl
```

- Five questions account for 3.5 of the 3.75 question-points 0.5 fps loses to 2 fps. In four, the deciding moment comes after its last frame; in one, the deciding object is barely visible.
- When 8 fps does worse, missing or stale evidence is ruled out, because its frames are a superset. The cause is not established. Some free-form answers are right where the letter choice is wrong, and some questions are debatable.
- An unpaired last sample is dropped at 1 fps and below. That hid a deciding frame in one of the 12 (204_5). Across all 110 questions, an older last frame at 0.5 fps shows no clear trend in accuracy.

### Limitations

- **Much of the set is guessable.** The model scores 51% with no video against 25% chance, and picks the right answer in all four rotations on 25 of 110 questions. 63 questions score the same at every rate, so few items separate the policies.
- **The mix is narrow.** 75 of 110 questions are causal or prospective reasoning. Six of nine tasks have six or fewer questions; do not rank rates on them. Little here tests brief events, where higher rates should matter most.
- **Some answers look debatable.** Seven questions score zero at every rate. Four ask what a speaker "might explain next", and in others a rejected option seems reasonable from the text (sample 233_1). The keys were not audited, and no question was removed.
- **Rate, freshness and pairing change together.** At 0.25 fps the newest sample is 4.6 s old on average, against 0.5 s at 2 fps, and one model pair merges frames 4 s apart. This does not show which one hurts.
- **Short histories only.** Questions stop at 231 s. At 8 fps the largest history already uses 81% of the context, so that rate cannot run much past 4.5 minutes. Long recall is untested.
- **Resized input.** All videos are scaled to 640 x 352, so small text may be lost equally at every rate.
- **Letter scoring only.** Accuracy compares the four letter logits. Open-ended answers were timed (median 11 to 13.5 tokens) but not graded.
- **One run.** On video 201 at 2 fps, a repeat gave identical choices and answers. The full split was not repeated. Rates always ran slowest first, after a warm-up.
- **Duplicate footage.** A coarse frame-similarity check over all 50 videos found none, but related series may share style. No held-out question or answer was inspected.

### Issues fixed in the harness

No future-frame leak or split leak was found in the original script. It had no warm-up, so the first rate absorbed start-up cost; it re-decoded for each rate; and it did not record answer latency, memory growth, a no-video baseline, per-task scores or intervals.

## Other candidates

[OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) offers dedicated backward tracing and current-scene tasks. Add it for independent validation after the pilot. Source videos require about 44 GB and the release includes non-commercial terms. [HD-EPIC](https://hd-epic.github.io/site/) has fine-grained action segments for duration-based stress tests, but needs a separate mapping from action intervals to answerable questions.
