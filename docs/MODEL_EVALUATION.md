# Expanded model evaluation: protocol, interpretation and reproduction

This evaluation measures the existing CubiCasa neural floorplan parser. It
does not measure furniture-layout quality, train new weights, or establish
physical room dimensions. The original three-image demonstration and its
results remain preserved.

## 1. Freeze the examples before looking at scores

The official archive contains 4,200 train, 400 validation and 400 test images.
Original split paths have no pairwise overlap. We select 20 official validation
images for development and 20 official test images for a final holdout check,
excluding the original three demonstration test images. Seed 2039 and equal
round-robin allocation across quality folders yield 7 colorful, 7 high-quality
and 6 high-quality architectural examples in each subset.

The acquisition manifest records each official archive member, original PNG
and SVG SHA256, file size and CRC32. The two selected partitions share no image
byte hashes. Selection is independent of model scores. Equal category allocation
does not reproduce the full dataset's distribution; these are small fixed
convenience subsets, not population samples or the full official benchmark.

- [Frozen examples and decision rule](model_evaluation/manifest.json)
- [Official split lists and their hashes](model_evaluation/official_splits.json)
- [Independent protocol and metric review](EVALUATION_PROTOCOL_REVIEW.md)

## 2. Compare only two settings on development

The checkpoint, architecture, RGB normalization and semantic decoder remain
unchanged. Compare maximum network input sides of 768 and 1024 pixels on the
same 20 validation images. Keep aspect ratio and score decoded masks at the
original image resolution against the authors' SVG rasterizer.

The rule was written into the manifest before new evaluation inference:

1. The equal mean of pooled non-background room mIoU and icon mIoU must improve
   by at least 0.01 (one percentage point).
2. Neither wall IoU nor door IoU may drop by more than 0.01.
3. Median network-plus-semantic-decoding time must be at most twice the baseline.

Choose 1024 only if every condition passes; otherwise retain 768. This is an
engineering decision rule, not a statistical-significance test. Evaluation
processes run sequentially on the same CPU. Other machine activity may still
affect timing, so these are recorded observations, not a general latency promise.

## 3. Freeze the decision, then run holdout once

`select_evaluation.py` writes `selection.json` containing the rule, measured
conditions, timestamp, selected input size and exact hashes of both development
reports. The holdout runner requires that file and cannot silently override
its selected input size. The holdout report binds the manifest and selection
hashes. Targeted Git attributes and explicit LF JSON writes preserve these
bindings across Windows and Linux checkouts. Python source hashes retain the
actual run's raw line endings; [source_portability.json](model_evaluation/source_portability.json)
maps them to canonical LF source hashes. `python scripts/verify_model_evidence.py`
checks exact JSON/HTML bytes and Python LF/CRLF equivalence without rewriting
the frozen results.

No alternate resolution is evaluated on holdout to choose a more flattering
score. Hashes and timestamps establish the recorded chain, not an external
attestation of execution time. The chosen setting is an evaluation candidate;
the application continues to use its existing 768 default until a separate
reviewed integration.

## 4. Understand the measurements

For one class, TP means correctly predicted pixels, FP means extra predicted
pixels and FN means missed true pixels:

- **IoU = TP / (TP + FP + FN):** overlap relative to everything that should or
  does belong to that class.
- **Precision = TP / (TP + FP):** how much of the prediction was correct.
- **Recall = TP / (TP + FN):** how much of the true class was found.
- **mIoU:** mean of class IoUs, including prediction-only errors. A class absent
  from both maps has undefined IoU and is excluded, rather than scored zero.
- **Pixel accuracy:** fraction of correctly labeled pixels. It can be high
  despite poor small-object detection because background/empty pixels dominate.

For illustration only, TP=8, FP=2 and FN=2 give IoU=8/12 and precision=recall=8/10.
These toy numbers explain the formula; they are not a measured image result.

Aggregate metrics sum image confusion matrices first. Large images therefore
contribute more pixels. They are different from an equal-weight mean of image
mIoUs. Original-size predicted/true class masks and color/error comparisons are
saved separately. Full-resolution decoding is not capped by network input size
and can consume substantial memory for large images.

Image-level bootstrap intervals describe resampling variability within these
selected examples; they do not justify a full-population accuracy guarantee.
Class precision/recall with a zero denominator is null, and their macros exclude
undefined values. The report records each head's evaluated and ignored pixels.

### A concrete development error, not a hypothetical failure

In `dev_10` (official `colorful/9245`) at 768, icon pixel accuracy is
**0.937511**, while door IoU is only **0.049980** and closet IoU **0.002060**.
The official icon map contains 15,018 door pixels, but only 1,011 pixels were
predicted as door; predicted door count is not the true-positive count.
The large empty region explains why overall pixel accuracy can still look high.

The room mask has pixel accuracy 0.859744 but mIoU 0.418087. Its ground truth
contains Background, Wall and Other room, while the prediction also introduces
Kitchen and Living room pixels. Those unsupported class predictions correctly
count as errors instead of disappearing from mIoU. The comparison image also
shows missed internal boundaries and errors around the angled lower extension.
Color/photographic distortion may contribute, but this experiment does not
isolate that cause. This case demonstrates an observed failure, not the failure
rate of every colored floorplan or a reason to remove the example from scoring.

## 5. Reproduce the evaluation

Install the documented developer environment and prepare the official source
and checkpoint first. The following commands are run from the repository root.
Acquisition is explicit developer setup, not a runtime download by HTML users.

```bash
python -m floorplan_backend.prepare_evaluation --count 20 --seed 2039 --workers 3
python -m floorplan_backend.evaluate --manifest docs/model_evaluation/manifest.json --data-root floorplan_backend/data/evaluation --partition development --max-side 768 --output docs/model_evaluation/development_768.json --artifact-dir floorplan_backend/data/evaluation/results/dev768
python -m floorplan_backend.evaluate --manifest docs/model_evaluation/manifest.json --data-root floorplan_backend/data/evaluation --partition development --max-side 1024 --output docs/model_evaluation/development_1024.json --artifact-dir floorplan_backend/data/evaluation/results/dev1024
python -m floorplan_backend.select_evaluation --manifest docs/model_evaluation/manifest.json --baseline docs/model_evaluation/development_768.json --candidate docs/model_evaluation/development_1024.json --output docs/model_evaluation/selection.json
python -m floorplan_backend.evaluate --manifest docs/model_evaluation/manifest.json --data-root floorplan_backend/data/evaluation --partition holdout --selection-file docs/model_evaluation/selection.json --output docs/model_evaluation/holdout_selected.json --artifact-dir floorplan_backend/data/evaluation/results/holdout
python scripts/build_model_analysis.py
python -m pytest -q tests/test_model_evaluation.py tests/test_evaluation_selection.py tests/test_evaluation_protocol.py
```

Published results are frozen evidence. For an independent rerun, copy the
manifest and official split file to a separate report directory and direct
development reports, selection and holdout outputs there. The selector refuses
to overwrite an existing decision. Timing will vary. Raw original evaluation
assets/masks stay under the ignored developer data directory; the acquisition
script and checksums reproduce them. The standalone analysis page embeds its
selected visual comparisons and requires no separate image downloads.

## 6. Keep the claims within scope

The original evaluation script uses rotation-based evaluation and additional
polygon reconstruction. This application scores bounded-resolution semantic
predictions without that ensemble and ignores the 21 junction heatmaps during
contour export. It does not reproduce the paper's benchmark protocol.

Some fixture types are mapped to no icon by the authors' label mapping. Thin
doors/walls can be missed; room components need not equal physical rooms.
Geometry, clearance and real dimensions still require user review. Model-mask
accuracy, polygon usability and independent furniture geometry checks are
different measurements. Neither softmax confidence nor high mIoU certifies a
safe or physically accurate arrangement.

## Actual results

The same 20 development images produced the following pooled metrics:

| Input maximum side | Room mIoU | Icon mIoU | Wall IoU | Door IoU | Median network + decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 | 0.681593 | 0.597316 | 0.717351 | 0.500190 | 5.265 s |
| 1024 | 0.667599 | 0.563579 | 0.725155 | 0.541797 | 7.3935 s |

The predeclared combined non-background objective changed from 0.607092 to
0.5823725, a decrease of about 2.47 percentage points; runtime increased by
about 1.40 times. The frozen rule therefore retains **768**. This does not mean
every class prefers the smaller image: door/window and most common icon IoUs
improved at 1024, while several room classes declined.

Class presence matters too. The development subset contains no true Bathtub
pixels. At 768 that class is absent from both maps and excluded (null); at 1024
false bathtub predictions give IoU zero and include it in the mean. Chimney has
only 2,303 true pixels, with IoU decreasing from 0.083227 to 0.013455. Inspect
the full per-class table instead of treating a single mean as every object's
performance. These observations do not change the already declared decision rule.

The selected 768 setting was then run on the separate 20-image holdout:

| Holdout measurement | Recorded value |
| --- | ---: |
| Room mIoU / non-background mIoU | 0.612536 / 0.585137 |
| Icon mIoU / non-empty mIoU | 0.588418 / 0.549413 |
| Wall / window / door IoU | 0.720200 / 0.709466 / 0.523384 |
| Door pixel precision / recall | 0.808191 / 0.597617 |
| Median / p95 network + semantic decoding | 5.7045 s / 11.49265 s |
| Process peak working set | approximately 2754.5 MiB |

Door precision/recall count **pixels**, not detected door instances. The
memory figure includes the interpreter, model, full-resolution predictions,
SVG parser and artifact export; it is not isolated neural-model memory.
The descriptive image-resampling mIoU intervals are [0.525204, 0.713768] for
rooms and [0.505650, 0.650744] for icons, based on 1,000 seeded replicates.
These show variability of the selected subset, not a guarantee for the whole
dataset or Korean apartment plans. The distinct development and holdout values
are not a paired improvement comparison.

There were **60 actual evaluation predictions** on **40 distinct new images**:
20 development at each of two settings and 20 holdout at the frozen setting.
The original demonstration and the separate tensor-inspection repetitions
are not counted in those totals. The checkpoint and application default were
not changed, and no training or fine-tuning was performed.

The measured tables and visual examples are generated from the frozen JSON in
[ModelAnalysis.html](../ModelAnalysis.html). The original three-image results
remain in [MODEL_VALIDATION_2026_12_01.md](MODEL_VALIDATION_2026_12_01.md); they
are a different subset and cannot serve as a same-data improvement baseline.
