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

Inspect the archive's naming and map the actual video IDs to paths in data/sb/map.json. Do not infer identity from alphabetical order. Start with one entry such as `{"201":"data/sb/videos/actual-filename.mp4"}` and verify sample 201 visually against its questions. Then run one video at 2 FPS.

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
- Output includes scores, choices, grid timestamps, token counts, cumulative synchronized ingest stage times and peak GPU allocation. Subtract last_sample_grid_s from time for sample-grid age. Actual source frames can be older. These runs are unpaced, excluding video decode from stage timings. Use scripts/realtime.py separately for queueing and end-to-end latency. Do not infer generation latency from multiple-choice scoring.
- The first shard leans toward causal and prospective reasoning. For a second run, use --first 101 with the 101–150 archive (8.22 GB). The same filter covers 114 questions on 49 videos across both splits and includes more text and counting. Shards 1 and 301 are also supported.
- Prior/Concurrent labels describe clue timing. They do not measure event duration. Keep the kitchen test for long-delay recall. For short-event misses, annotate visible intervals on a development subset and separate missed observations from wrong answers when evidence was present.

## Other candidates

[OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) offers dedicated backward tracing and current-scene tasks. Add it for independent validation after the pilot. Source videos require about 44 GB and the release includes non-commercial terms. [HD-EPIC](https://hd-epic.github.io/site/) has fine-grained action segments for duration-based stress tests, but needs a separate mapping from action intervals to answerable questions.
