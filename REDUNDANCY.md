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
