# Room Planner model analysis

CubiCasa labels pixels in a floorplan. The application then converts those
labels to reviewed geometry, applies a measured scale, and searches furniture
positions. **The CNN does not generate the furniture arrangement.** Start with
the [step-by-step walkthrough](MODEL_WALKTHROUGH.md) for the short explanation.
[Actual execution evidence](model_inspection.json) records one real sample;
this inspection is separate from ground-truth accuracy evaluation.

## Model selection and provenance

The official CubiCasa5K `hg_furukawa_original` hourglass CNN was selected because
its classes cover the rooms, walls, doors, windows and fixtures needed by the
planner. This is a task-fit rationale; no head-to-head architecture benchmark
is claimed.

- [Pinned architecture source](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/floortrans/models/hg_furukawa_original.py).
- Source commit: `c34440266665a11f4484eb06cd2e4b7d72ad76c1`.
- Checkpoint: `model_best_val_loss_var.pkl`, 208,651,193 bytes.
- Verified SHA-256: `dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`.
- Actual parameter count: **17,354,456**, counted from `model.parameters()`.
  Checkpoint bytes are not a parameter count.
- Download provenance and separate source/data noncommercial licenses are in
  the [backend README](../floorplan_backend/README.md) and
  [third-party notices](../THIRD_PARTY_NOTICES.md).

`load_model()` constructs the pinned architecture and loads the complete
`checkpoint["model_state"]` with `strict=True`, then calls `eval()` and caches
the model. The original training-only pose-model initializer is unnecessary
because the complete checkpoint replaces the parameters. No training or
fine-tuning is performed. Inference uses `torch.inference_mode()`; parameter
`requires_grad` flags do not mean training occurred.

## Input: an image becomes a tensor

Code: [`predict_masks()`](../floorplan_backend/inference.py).

1. Decode the image, apply EXIF orientation and convert to RGB.
2. Initially preserve aspect ratio and bound the longest side to `max_side`,
   768 px by default. Each resized dimension is then at least 64 px; extremely
   thin inputs can therefore be distorted by that minimum-size clamp.
3. Convert to float32 and reorder `[H, W, 3]` into `[1, 3, H, W]`: one image,
   three RGB channels, height and width.
4. Normalize using `2 * pixels / 255 - 1`: 0 becomes -1 and 255 becomes 1.

Actual December 6 input: `dist/data/floorplan/cubicasa_01.png`, originally
**2319 x 1555 px**, became **`[1, 3, 515, 768]`**. Its normalized range was
**-0.639216 to 1.0**. The formula permits [-1, 1], but this resized image did
not contain every intensity. No physical meters are inferred.

## Architecture: smaller grids, then spatial recovery

Code: [`Residual.forward()`, `hg_furukawa_original.forward()` and `_upsample_add()`](../floorplan_backend/vendor/CubiCasa5k/floortrans/models/hg_furukawa_original.py).

The stem applies a 7 x 7 stride-2 convolution, batch normalization, ReLU,
2 x 2 max-pooling and residual blocks. The hourglass repeatedly reduces
spatial resolution, processes several scales, and upsamples deep features
while adding shallower lateral features. This combines context and spatial
detail. Hooked tensor sizes do not prove that any internal channel represents
a particular human-interpretable concept.

A residual block has 1 x 1, 3 x 3 and 1 x 1 convolutions with normalization
and activation, followed by addition of its skip path: `F(x) + skip(x)`.
A 1 x 1 projection aligns unequal channel counts. The addition is not
concatenation.

Selected **observed** shapes use `[batch, channels, height, width]`:

| Stage | Source module | Observed output |
|---|---|---|
| First image features | `conv1_` | `[1, 64, 258, 384]` |
| Stem pooling | `maxpool` | `[1, 64, 129, 192]` |
| Stem residual output | `r04` | `[1, 256, 129, 192]` |
| First lower scale | `r13_a` | `[1, 256, 64, 96]` |
| Second lower scale | `r23_a` | `[1, 256, 32, 48]` |
| Third lower scale | `r33_a` | `[1, 256, 16, 24]` |
| Deepest features | `r45_a` | `[1, 512, 8, 12]` |
| Upsample; add `r43_b` | `upsample4`, `r4_` | `[1, 512, 16, 24]` |
| Upsample; add `r33_b` | `upsample3`, `r3_` | `[1, 512, 32, 48]` |
| Upsample; add `r23_b` | `upsample2`, `r2_` | `[1, 512, 64, 96]` |
| Upsample; add `r13_b` | `upsample1`, `_upsample_add` | `[1, 512, 129, 192]` after alignment |
| Class projection | `conv4_` | `[1, 44, 129, 192]` |
| Final stride-4 transposed convolution | `upsample` | `[1, 44, 516, 768]` |

A real alignment detail occurs with the odd input height: `upsample1` emits
`128 x 192`, while `r13_b` emits `129 x 192`. The official `_upsample_add()`
bilinearly resizes the deep feature before adding the lateral one. The final
raw output is **516 px high**, although the model input was 515 px high.
Consumers must not assume identical input/output dimensions. All 27 observed
module records are in the JSON.

## Output: the 44 channels have three roles

| Zero-based slice | Count | Meaning | Current exporter |
|---|---:|---|---|
| `0:21` | 21 | Junction heatmaps | Sigmoid inside the model; **unused** here |
| `21:33` | 12 | Room-class logits | Resize, softmax over 12 classes, pixel argmax |
| `33:44` | 11 | Icon-class logits | Resize, softmax over 11 classes, pixel argmax |

Not all 44 channels are probabilities. The actual junction range was
approximately `6.27e-13` to `0.844372`; room logits were **-38.721836 to
25.658022**, and icon logits **-30.334612 to 18.340460**. Signed logits are
valid raw class scores. Semantic softmax is applied later and separately to
room and icon groups.

Room classes: Background, Outdoor, Wall, Kitchen, Living room, Bedroom,
Bathroom, Hallway, Railing, Storage, Garage, Other room.

Icon classes: Empty, Window, Door, Closet, Electrical appliance, Toilet,
Sink, Sauna bench, Fireplace, Bathtub, Chimney.

## Masks become application polygons

Code: [`predict_masks()`, `polygons_from_mask()` and `build_sample()`](../floorplan_backend/inference.py).

The decoder bilinearly resizes semantic logits to the original **1555 x 2319**
mask grid before softmax and argmax. It produces two class-index masks, not
furniture positions. Resizing logits before argmax preserves continuous class
scores during interpolation.

The contour exporter uses OpenCV `RETR_CCOMP`, retains holes, simplifies
boundaries with `approxPolyDP`, and filters small components with explicit
area thresholds. `build_sample()` groups room classes into usable rooms,
wall/railing obstacles, doors, windows and fixed fixtures. Vertices remain in
original-image pixels, with origin at the upper-left corner.

This input produced 16 room regions, 16 wall regions, 17 door regions,
28 window regions and 26 fixture regions. These are **predicted components**,
not verified physical object counts. One room can split into several regions;
thin structures can disappear; contours can be self-touching or invalid.
This is a semantic-contour exporter, not the authors' complete junction-based
vector reconstruction pipeline. The first 21 channels remain unused.

`meanModelProbability` is a mean softmax value in a region, not a calibrated
probability that its boundary, clearance or geometry is physically correct.

## Reviewed geometry becomes a layout

The user checks geometry and supplies a known real length for pixels per
meter. The browser converts furniture meters to pixels, applies polygon hard
constraints and walking-width checks, and runs seeded multi-start search.
The English requirements parser is explicit grammar. These are downstream
application operations, not learned CubiCasa outputs or an LLM/VLM.

The model does not infer physical scale, complete door swings, structural
heights, ergonomic certification, furniture positions or layout-quality
scores. Standalone HTML provides embedded real sample predictions and browser
editing/search. New-image neural analysis needs the prepared Python service.

## Actual inspection, timing and reproduction

The December 6 run used Python 3.14.2, PyTorch 2.11.0+cpu, NumPy 2.4.0,
Pillow 12.0.0 and four CPU threads on the recorded Windows machine. Three
uninstrumented repetitions produced **identical room and icon masks**.

| Measurement | Observed time | Scope |
|---|---:|---|
| `load_model()` | 1.714 s | Architecture/checkpoint/CPU eval setup; excludes imports/downloads |
| Instrumented prediction | 8.621 s | Image preparation, network with hooks/range reductions, full-size semantic decoding; not clean forward timing |
| Separate contour export | 3.176 s | `build_sample()` contours, simplification, holes, region confidence; excludes JSON/HTTP/search |
| Uninstrumented network plus semantic decoding | Median **5.836 s** | Runs 7.158, 5.305, 5.836 s; excludes image/model load, polygons and HTTP |

These are one-input, one-machine observations, potentially sharing resources
with other work. They are not browser latency or evidence of improvement or
regression against earlier timings.

After preparing the local official assets, run:

```bash
python -m floorplan_backend.inspect_model --max-side 768 --repeats 3 \
  --output docs/model_inspection.json
```

The script downloads nothing. It verifies the checkpoint hash, observes actual
forward hooks, removes the hooks, checks the channel/range contract and repeated
masks, and writes JSON. It does not calculate accuracy without ground truth.

## Accuracy evaluation is a separate measurement

The existing December 1 demonstration compares the first three original
official test SVGs with raw semantic masks. Its documented aggregate room
mIoU remains **0.643775**, icon mIoU **0.604836**, and door-class IoU
**0.625563**. It is not the full 400-image benchmark. This December 6 tensor
inspection does not replace or expand that accuracy evaluation.

For a class, `IoU = TP / (TP + FP + FN)`. Mean IoU averages classes with a
nonempty union; a class absent in both truth and prediction is undefined,
not perfect. Aggregate metrics use summed confusion matrices, not the mean of
per-image mIoUs. Icon pixel accuracy is dominated by Empty, so inspect
foreground and per-class metrics. Simplified polygons do not replace raw masks
in semantic evaluation.

## Expanded development and separate holdout results, December 6

The [fixed manifest](model_evaluation/manifest.json) contains **20 official
validation images for development and 20 separate official test images for
holdout**. Image/annotation hashes are retained. The partitions do not share an
image, and the new holdout excludes the original three demonstration folders.
The two development configurations use the same 20 inputs: this is 40 unique
images and 60 image/configuration evaluations, not 60 unique images.

| Actual run | Images | Room mIoU | Icon mIoU | Median inference |
|---|---:|---:|---:|---:|
| [Development, 768 px](model_evaluation/development_768.json) | 20 | 0.681593 | 0.597316 | 5.2650 s |
| [Development, 1024 px](model_evaluation/development_1024.json) | 20 | 0.667599 | 0.563579 | 7.3935 s |
| [Separate holdout, selected 768 px](model_evaluation/holdout_selected.json) | 20 | 0.612536 | 0.588418 | 5.7045 s |

The [frozen development decision](model_evaluation/selection.json) retained
768 px. Its combined non-background room/icon mIoU was 0.607092 at 768 and
0.5823725 at 1024, a change of **-2.472 percentage points**; the median time
ratio was **1.404**. The higher setting did not pass the required combined-score
gain. Individual classes behaved differently: wall and door IoU improved at
1024 in development, so it would be incorrect to claim that every class became
worse. The decision references both development-report hashes; the holdout
report binds the exact frozen selection hash and does not choose a new setting.

This compares input resolution, **not different architectures or fine-tuned
weights**. The checkpoint and the application's existing 768-pixel default
remain unchanged. No model improvement is claimed. Development and holdout
contain different images, so their numerical difference is not a paired
improvement test.

On the separate holdout, **Door IoU was 0.523384**, **Window IoU 0.709466**
and **Wall IoU 0.720200**. Door pixel precision/recall were **0.808191 /
0.597617**. These are pixel-label metrics, not whole-door detection rates.
Icon pixel accuracy was 0.977665, illustrating why a high background-dominated
accuracy must not replace per-class inspection.

The report includes all class IoU, precision, recall, support/predicted pixel
counts, per-image results, source/environment hashes, actual color comparisons
and original-resolution raw masks. Image-resampling intervals use 1,000
repetitions, seed 2039. The descriptive 95% percentile ranges for aggregate
mIoU were **[0.525204, 0.713768]** for rooms and **[0.505650, 0.650744]** for
icons. These describe variability within this fixed convenience subset;
they are not population-generalization coverage guarantees.

Inference times include network forward, full-resolution interpolation,
softmax and class selection, excluding image/model loading, contour export
and HTTP overhead. The holdout p95 was 11.49265 s. Timings describe this
recorded CPU environment, not browser latency or a hardware speed claim.

Open [the standalone learning report](../ModelAnalysis.html) for six learning
stages, the observed module shapes, all per-class and per-image results, and
embedded real comparison cases. Gallery examples are selected after scoring
to show low/middle/high results; that choice does not change the evaluated
sample or any metric. Rebuild it from completed evidence with:

```bash
python scripts/build_model_analysis.py
```

The builder verifies manifest, image/checkpoint and frozen-decision hashes
before embedding the report; incomplete evidence stops generation. The
original three-image demonstration and its metrics above remain separate.

Model accuracy, polygon quality, physical measurement, layout feasibility and
human preference are separate questions. Passing geometry tests does not
establish CNN accuracy or whether a person likes the arrangement.
