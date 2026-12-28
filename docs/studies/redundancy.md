# How much changes between visual token groups?

From the repo root on the GPU machine, with the existing StreamingBench development map, run

```sh
uv run python -m scripts.redundancy
```

Run on an idle GPU so it won't distort timing runs. This calls the existing
VideoSession encoder at 2 FPS and 640 × 352. It loads the usual engine but
never runs language prefill or decoding. The pilot uses four 12-second
development excerpts (207, 216, 204, 244), 48 pairs and 44 comparisons.
No questions, answers or held-out videos are needed.

Open results/redundancy/index.html beside its PNGs. Each row shows two
previous frames, two current frames and their post-merger cosine change map.
An orange cell means large directional change. A moving camera can change
every cell even when the objects stay the same. The map assumes row-major
merged tokens. Check alignment visually before drawing spatial conclusions.

## Compare scenes

Inspect the frames and edit only the scene column in pairs.csv. Label each
transition static, camera, object, cut, mixed or unknown. Use cut for a shot
boundary, camera for global motion, object for local movement with stable
background, static for negligible motion. Leave ambiguous cases mixed or
unknown. Don't use the embedding scores to decide. Rebuild the grouped table
without another GPU run.

```sh
uv run python -m scripts.redundancy --report-only
```

If a category is missing, use a fresh output directory and a CSV manifest
with real clips. Paths are relative to the repository root or absolute.
Times are integer seconds, end exclusive. Include the previous pair for a cut.

```csv
path,start,end,scene
data/kitchen.mp4,0,10,unknown
```

```sh
uv run python -m scripts.redundancy --manifest clips.csv --out results/scene-study
```

## Read the results

- run.json records the pinned model and ordered clip list. Each NPY holds the
  consecutive cosine maps in CSV order for one clip, shape (changes, 11, 20).
- pairs.csv reports cosine across corresponding positions and absolute numeric
  difference percentiles over all components. Relative L2 divides the norm
  of the difference by the current group's norm. High cosine can hide scale changes.
- summary.json averages metrics per transition. Byte savings use sums of bytes.
  The full stream pays for one independently compressed initial group per clip
  in both methods. Scene rows compare only the labeled transitions.
- Each group uses fresh zlib level 1 after identical byte-plane separation.
  BF16 XOR is reversible given the prior group. Separately, the arithmetic
  difference is compressed as FP32 against an FP32 baseline. Subtraction
  can round, so this second measurement is diagnostic. Negative savings mean
  expansion. Neither comparison measures network latency, fewer tokens,
  task accuracy or a learned codec's achievable compression.

Keep frames and paths local. Share summary.json and pairs.csv for analysis.

## Results, 2026-12-22

16 clips of 12 seconds, 176 transitions: the pilot plus 12 more real clips, since the pilot had no static or camera transitions and one cut. All from development footage. Data: `evals/redundancy/{pilot,scene-study}`. Scene labels were set from frames and pixel motion before any embedding was computed, and not changed afterwards.

| Scene | Transitions | Mean cosine | Cells ≥ .99 | Relative L2 | XOR savings | FP32 Δ savings |
|---|---|---|---|---|---|---|
| static | 18 | 0.955 | 49.8% | 0.33 | 7.9% | -9.1% |
| object | 62 | 0.850 | 19.0% | 0.64 | 1.2% | -21.7% |
| camera | 33 | 0.808 | 9.0% | 0.71 | -0.5% | -25.1% |
| mixed | 50 | 0.701 | 2.0% | 0.93 | -3.4% | -31.5% |
| cut | 13 | 0.629 | 1.4% | 1.04 | -4.1% | -33.3% |
| all | 176 | 0.794 | 14.2% | 0.73 | -0.1% | -24.7% |

- **Lossless deltas do not pay.** XOR saves nothing overall and 7.9% on static scenes. Compressing each group alone already gives 27.5%.
- **Cosine has a high floor.** Hard cuts still average 0.63, so 0.8 is not "80% the same".
- **Maps are aligned.** Disappearing captions, a fixed overlay across cuts and a moving person light up, or stay dark, in the right cells. Row-major order holds visually.
- **A token is not a local patch.** Of 761 cells whose pixels are exactly equal in both pairs, 17% fall below cosine 0.9 and the lowest is 0.34. The vision encoder attends across the whole frame, so a change elsewhere can move an unchanged cell.
- **Smooth areas are the least stable.** Among cells with under 2/255 mean pixel change, 53% of the flattest fall below 0.9 against 10% of the most textured. This is why blank table changes more than the bricks in sb207.
- **Pixel change is only a partial guide.** Its rank correlation with 1 - cosine is 0.57 over 38,720 cells.

Limits: these clips were picked to cover scene types, not to represent typical video, so the "all" row is not a population average. Transitions within a clip are correlated. Claude set the labels from contact sheets; nobody has checked them. Camera is uneven: 22 of 33 come from room scans stored at 1 frame/s (cosine 0.79), 7 from a slow zoom on a photo (0.95) and 4 from a walking camera (0.66). Static scenes include compression noise and slight motion. Similarity says nothing yet about whether reusing a token would change an answer.
