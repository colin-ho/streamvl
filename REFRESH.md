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
| OVO-Bench subset | New: 584 current-scene, 371 recall | 955 | 359 | 21.6 GB |

`scripts/questions.py` holds the selection rules, which use only annotations and file sizes. StreamingBench videos divisible by five stay held out. A fifth of OVO-Bench videos (225 questions, 75 videos), chosen by hashing file names, are held out the same way. Neither is downloaded or scored.

OVO-Bench spans first-person video, cooking, instructions, films and web video, indoor scans and games. "Recall" is its episodic-memory and action-sequence tasks, and "current" its six real-time tasks. For StreamingBench these mean Prior and Concurrent clue labels, a looser split, so the two are not pooled.

## Analysis plan

Written before scoring any new footage.

1. **Main test:** refresh minus 0.5 fps on OVO-Bench current-scene questions. It generalizes if the 95% interval, resampling videos, is above zero.
2. **Side effect:** refresh minus 0.5 fps on OVO-Bench recall. A lower bound under -2 points means harm is not ruled out.
3. **Is it enough:** refresh minus 2 fps on all new questions. It counts as a substitute if the lower bound is above -2 points.

StreamingBench 101-150 is a second check of 1. Task, sample-age and history-length tables are exploratory. Nothing will be tuned on these results.

## Reproduce

```sh
mkdir -p data/ovo && curl -fL https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json -o data/ovo/ovo_bench_new.json
uv run scripts/fetch_videos.py sb101
uv run scripts/fetch_videos.py ovo
for s in sb201 sb101 ovo; do uv run scripts/refresh_eval.py $s --out results/refresh-$s.jsonl; done
python3 scripts/refresh_eval.py --summarize results/refresh-sb101.jsonl results/refresh-ovo.jsonl
```

Runs append one video at a time and resume where they stopped. OVO-Bench is CC BY-NC-SA 4.0, so its videos and question text stay out of this repo.

## Known limits before running

- Neither benchmark labels how long an event stays visible, so short-lived events are only covered indirectly, by sample age and by the action and counting tasks.
- OVO-Bench's repetition, step and wait-for-evidence tasks need different scoring and are not used. Its hallucination task is left out because its key is always "Unable to answer".
- Dropping files over 500 MB removes 54 questions, mostly long game videos.
- Refresh changes two things at once: newer frames, and one more pair. This comparison cannot separate them.
