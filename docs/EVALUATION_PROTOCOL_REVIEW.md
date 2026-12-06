# Independent review of the floorplan evaluation protocol

This review distinguishes source/label correctness from new measured model
accuracy. It does not constitute a full CubiCasa benchmark or a furniture-layout
quality assessment. The expanded evaluation must preserve a development/holdout
boundary and report every selected image, including failures.

## Source and label alignment

The application pins CubiCasa source to
`c34440266665a11f4484eb06cd2e4b7d72ad76c1`. Inspection of that source and the
existing application establishes the following:

| Check | Source-supported finding |
| --- | --- |
| Ground-truth image coordinates | The official loader reads `F1_scaled.png`, obtains its height/width, and calls `House(model.svg, height, width)`. The application follows this order and evaluates at original scaled-image resolution. |
| Ground-truth plane order | `House.get_segmentation_tensor()` concatenates rooms/walls first and icons second. Existing `truth[0]` and `truth[1]` assignments are correct. |
| Network channel order | The upstream evaluation uses `[21, 12, 11]`. Application slices `21:33` and `33:44` match room and icon logits respectively. |
| Junction channels | The architecture applies sigmoid to channels `0:21`. The application currently does not use these heatmaps for its contour-based geometry. |
| Class IDs | Room IDs are 0 through 11 and icon IDs are 0 through 10. Bathroom/Bath, Living room/Living Room and Fireplace/Fire Place are display-name aliases, not different labels. Door is icon class 2; wall is room class 2. |
| RGB and normalization | The official loader converts BGR to RGB and uses `2 * pixels / 255 - 1`. The application uses RGB and the same normalization. |

Primary source references:
[official loader](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/floortrans/loaders/svg_loader.py),
[annotation parser and class mappings](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/floortrans/loaders/house.py),
[architecture](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/floortrans/models/hg_furukawa_original.py),
and [official evaluation](https://github.com/CubiCasa/CubiCasa5k/blob/c34440266665a11f4484eb06cd2e4b7d72ad76c1/eval.py).
Application paths are `floorplan_backend/inference.py` and
`floorplan_backend/build_demo.py`.

The original annotations contain many categories, but the pretrained segmentation
heads merge them into 12 room and 11 icon classes. Some fixed objects, including
several shower and cabinet types, map to `None` in `icons_selected` and are
skipped by the parser. Thus icon accuracy cannot establish detection of every
fixed facility. User review and manual fixture correction remain necessary.

## Metrics that must remain distinct

- **Pixel-pooled mIoU:** sum confusion matrices before calculating class IoU.
  A larger image contributes more pixels. This is the existing demo's aggregate
  definition.
- **Mean per-image mIoU:** calculate mIoU per image, then average images with
  equal weight. This is a different summary and must have a separate label.
- **Class support:** average only classes present in ground truth or prediction.
  A class absent from both has undefined IoU and is represented as `null`, not
  an invented zero or perfect score. Prediction-only classes still count as errors.
- **Background:** report all-class and background-excluded means distinctly.
  Icon pixel accuracy can be dominated by empty pixels; door/window/wall
  class metrics are needed for application interpretation.
- **Rare classes:** precision and recall require an explicit zero-denominator
  policy and class counts. Do not silently drop a prediction-only false-positive
  class from the evaluation.
- **Geometry and instances:** semantic mask IoU does not measure room-instance
  count, polygon validity, door connectivity, furniture feasibility or known
  physical dimensions. Those need separately labeled checks.

Confusion-matrix code must reject incompatible shapes and invalid predicted
class values. Ignoring invalid ground-truth labels, if supported, needs an
explicit policy. Reports should preserve raw integer matrices so independent
checks can recompute summaries rather than trusting rounded displayed values.

## Split protocol and leakage checks

Independent inspection of the acquired official split lists gives the counts
below. Every path is unique within its split, and train/validation/test have
zero pairwise path overlap. This does not establish absence of visual duplicates.

| Official split | Total | `high_quality_architectural` | `colorful` | `high_quality` |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,200 | 3,217 | 158 | 825 |
| Validation | 400 | 245 | 51 | 104 |
| Test | 400 | 270 | 67 | 63 |

The locally retained original test list also has 400 rows and 400 unique paths,
matching the acquired test list.
The three previously inspected test examples are:

- `high_quality_architectural/1191`
- `high_quality_architectural/2536`
- `high_quality_architectural/2530`

The new protocol targets 20 official-validation examples for development and
20 other official-test examples for final holdout evaluation. The old three
are excluded from the new holdout. Selection is deterministic, recorded before
accuracy is measured, and balanced across the available quality categories.
This balancing creates a small, intentionally selected subset rather than
a population-representative random sample of all 5,000 floorplans.

Checks must establish official split membership, unique paths, no cross-split
path overlap, no legacy-three leakage, and no exact duplicate image hashes
between the selected development and holdout groups. File hashes detect byte
duplicates and changed assets; they cannot establish that differently encoded
images never depict the same underlying building.

The selected inference configuration and development evidence must be frozen
before holdout metrics are produced. Final reports bind to the manifest and
selection decision using content hashes. Holdout results may describe errors,
but must not be used to choose a new winning configuration. A later changed
method needs a new, honestly labeled experiment.

Protocol checks on the acquired manifest verified 20 development and 20
holdout examples, each containing 7 `colorful`, 7 `high_quality` and 6
`high_quality_architectural` images. All 80 acquired image/SVG file hashes
matched the manifest, selected image byte hashes were disjoint across
partitions, and the legacy three were absent from holdout. This verifies
membership and file integrity, not model accuracy.

`tests/test_evaluation_protocol.py` recomputes reported class ratios and pooled
matrices with independent Python integer/Fraction arithmetic. After the actual
reports were produced, all **9 checks passed with no skips** (3.02 seconds on
the validation machine). This includes each report's 20-image coverage,
per-image and pooled class IoU/precision/recall/support, all acquired file
hashes, manifest binding, development-report hashes and the frozen selection
referenced by holdout. Recorded timestamps place both development reports
before selection and holdout after selection. A timestamp/hash chain checks
the recorded evidence; it is not an external attestation of real-world chronology.

## Independently recomputed actual results

| Report | Images | Maximum input side | Room mIoU | Icon mIoU | Door IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development baseline | 20 | 768 | 0.681593 | 0.597316 | 0.500190 |
| Development candidate | 20 | 1024 | 0.667599 | 0.563579 | 0.541797 |
| Selected-setting holdout | 20 | 768 | 0.612536 | 0.588418 | 0.523384 |

These are pixel-pooled means with the class-presence policy above. The two
development runs use the same images. Higher resolution improved door IoU
but reduced overall room and icon mIoU on this development subset, so a general
accuracy improvement is not supported. The recorded rule uses the equal mean
of non-background room/icon mIoU plus obstacle and runtime conditions; the
candidate failed its minimum combined-gain condition. The decision retained
768 before holdout was evaluated. Holdout door precision is 0.808191 and recall
is 0.597617; those values do not establish physical door accessibility.

All three reports bind to manifest SHA256
`66b0eb8e054cf5d1a909e2c4ffdab91bec5232d0b9181ceb1d8bb306c8ff4920`.
Holdout binds to selection SHA256
`8206e7a089c0eeb72348a5b2d273aef2d020a94261c185f986477d98f5a77525`.
The original three-image demonstration metrics remain historical measurements
on different inputs and are not a direct before/after comparison with these
20-image holdout results.

## Limits on comparisons and claims

The original `eval.py` enables rotation-based evaluation and also evaluates
polygon reconstruction. The application's bounded-resolution semantic masks
and contour geometry are a different inference protocol. Expanded application
metrics must not be described as reproducing the paper's full benchmark.

Runtime summaries should distinguish model loading from warm inference and
record input dimensions, maximum side, CPU/GPU, thread count and software
versions. Different machines, image sizes and resolutions prevent a simple
speed comparison with historical timings.

The pretrained checkpoint and official source remain the AI component. This
increment does not claim training, fine-tuning, browser inference, all-category
recognition, physical-scale estimation, or a full-dataset benchmark. A small
convenience subset does not justify a formal population-accuracy guarantee.
