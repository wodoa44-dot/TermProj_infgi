# A conservative Door choice after two rejected experiments

This third experiment retains the unchanged official CubiCasa CNN, four-view
Wall inference and original-view Door score adjustment. It tightens the Door
precision-drop budget before selecting from already recorded development
measurements and testing another 20 unseen images. It does not train a model,
rerun development prediction, or silently replace either earlier result.

The third paired test is complete: **both target IoUs improved and all six
predeclared promotion conditions passed** on these 20 new images. The fixed
profile is `max_side = 768`, `wall_alpha = 1`, `door_bias = 0.5`, selected at
`2026-12-06T08:43:28.238672+00:00` before third-test inference. Passing this gate
is evidence for this subset and profile; generating a report does not deploy an
app change. The [standalone final comparison](../ConservativeComparison.html)
keeps both earlier failed attempts clearly labeled as historical results.

| Target | Baseline IoU | Candidate IoU | Change | Precision before / after | Recall before / after |
|---|---:|---:|---:|---:|---:|
| Wall | 0.688554 | 0.744911 | +5.6357 percentage points | 0.823732 / 0.852739 | 0.807538 / 0.854883 |
| Door | 0.519400 | 0.532424 | +1.3024 percentage points | 0.766986 / 0.729135 | 0.616715 / 0.663696 |

Wall precision and recall both improved. Door recovered more truth pixels,
while its precision decreased by **0.037851 (3.7851 percentage points)**, within
the frozen 0.04 limit by only 0.002149. That remaining margin is small. Door
false-positive pixels increased from 47,278 to 62,215, while missed Door pixels
fell from 96,717 to 84,862. A passed guard does not remove that precision/recall
tradeoff or guarantee that the guard will pass on another image distribution.

The 1,000 matched-image resamples gave descriptive pooled-IoU-change intervals
of +3.6144 to +7.2931 percentage points for Wall and +0.3689 to +2.0679 for Door.
Wall improved on 18 image pairs and decreased on 2; Door improved on 15 and
decreased on 5. Both target metrics were defined for all 20 pairs. These are
pixel-level fixed-subset results, not whole-door accuracy or population coverage.

Source: [the third paired report](conservative_improvement/paired_test.json),
[frozen development selection](conservative_improvement/selection.json), and
[third protocol](conservative_improvement/protocol.json).

## 1. Understand the two failures and control the next input sample

| Attempt | Its own paired-test Wall IoU change | Its own paired-test Door IoU change | Decision |
|---|---:|---:|---|
| 1: fixed score offsets | -0.5123 percentage points | +2.0923 percentage points | Rejected: Wall gain and precision conditions failed |
| 2: four-view Wall, Door offset 1 | +5.0975 percentage points | +1.5034 percentage points | Rejected: Door precision fell 9.5614 points, beyond its 8-point limit |

The [first report](../RecognitionComparison.html) and
[second report](../RotationComparison.html) preserve those outcomes. Their test
images are different, so those table rows are not a direct comparison between
methods. Each change is relative to its own same-image baseline.

The third protocol responds to the observed precision problem by reducing the
permitted Door precision decrease from 0.08 to **0.04**. This is an adaptively
planned next experiment, so all earlier inspected test images must be excluded
from its new test. The seed-2042 plan selects 20 new official-test folders and
excludes all **83** earlier image identities: 20 retained validation images,
three original demonstrations and three previously evaluated 20-image test
subsets. Its 7/7/6 category balance is a small designed subset, not population
sampling or the full CubiCasa benchmark.

Original image and SVG hashes, input size, checkpoint and class vocabulary are
fixed within every new before/after pair. The baseline decodes the original
orientation; the candidate can also consume the three extra rotated Wall views.

## 2. Align four Wall views without changing the CNN

The model still predicts 44 channels: 21 junction heatmaps, 12 room classes and
11 icon classes. Wall is local room class 2 and Door is local icon class 2.
The semantic exporter does not use the junction channels.

Prepare the original RGB tensor with the existing resize limit 768 and
normalization. Run the same checkpoint on that tensor and its 90-, 180- and
270-degree quarter-turns. For each view, interpolate room logits to the rotated
original image dimensions, obtain the Wall softmax map, and invert the rotation
into the same original pixels. Average the four FP32 Wall maps.

There are **four total CNN forwards, three extra beyond baseline**. No new
annotation enters that computation. Extra views and their alignment must be
counted as work, rather than reported as inexpensive cached decoding.

## 3. Balance Door precision and recall with separate parameters

```text
mean_wall = mean(four inverse-aligned Wall scores)
mixed_wall = (1 - wall_alpha) * original_wall + wall_alpha * mean_wall
non_wall_score = (1 - mixed_wall) * original_non_wall_relative_share
adjusted_door_logit = original_view_door_logit + door_bias
```

The non-Wall room classes retain their original relative proportions while
sharing the remaining score mass. The icon head is not ensembled. With alpha 0
and Door offset 0, masks and confidence arrays must exactly match baseline.

Door offset 0.5 makes Door less competitive than offset 1. This can reduce false
Door pixels but can also give back recall; it does not guarantee a better IoU.
Precision asks how many predicted Door pixels are correct, while recall asks
how many true Door pixels were recovered. Both are pixel metrics, not whole-door
detection or a guarantee of safe door clearance. Averaged or softmax-derived
scores are not empirically calibrated reliability estimates.

## 4. Reuse development measurements honestly, then freeze the choice

The [development report](conservative_improvement/development_grid.json)
identifies the exact prior V2 report in `developmentReuse`: path, SHA256,
measurement manifest/protocol/source hashes, original environment and original
measurement time. `predictionRecomputed` is false. `headResults`, baseline
counts and per-image identities are inherited exactly; their inference timings
are V2 measurements, not new V3 timing results.

Only orchestration, eligibility and selection are new. Evaluate the same 25
alpha/Door-offset combinations, each axis `0, 0.25, 0.5, 0.75, 1`, against the
[third protocol](conservative_improvement/protocol.json):

| Development condition | Wall | Door |
|---|---:|---:|
| Minimum IoU increase | 0.002 | 0.01 |
| Maximum precision decrease from baseline | 0.05 | **0.04** |

There is no absolute precision floor. Each head's non-target mean-IoU decrease
must be at most 0.01, excluding local classes 0 and 2 and omitting undefined
IoUs. Select the greatest equal mean Wall/Door IoU among eligible pairs; ties
prefer smaller alpha plus absolute Door offset. The 25 rows are measured-score
combinations, not 25 trained networks.

On the **retained development inputs only**, the selected profile had:

| Target | Baseline IoU | Selected IoU | Baseline precision | Selected precision | Baseline recall | Selected recall |
|---|---:|---:|---:|---:|---:|---:|
| Wall | 0.717351 | 0.759810 | 0.865615 | 0.889108 | 0.807252 | 0.839351 |
| Door | 0.500190 | 0.519543 | 0.782971 | 0.751264 | 0.580702 | 0.627479 |

These are reused development measurements under the new eligibility rule, not
third-test results. The selected Door precision decrease is 0.031707 on these
development inputs, within 0.04. The choice was frozen before third-test inference.

## 5. Inspect every new paired result, including regressions

The acquired [third manifest](conservative_improvement/manifest.json) preserves
the original 20 development records and the frozen identities of another 20
test images. The test plan, complete input/annotation hashes, official checkpoint,
source hashes, reused measurement provenance, protocol and selected profile are
bound across the evidence files. No result may be substituted from an earlier
test subset.

Fresh original-member files came from Kaggle `qmarva/cubicasa5k` version 4. Six
reference members matched previously verified official hashes. Each fresh image
and annotation has a recorded SHA256 and source URL. This is not full mirror-ZIP
checksum verification or an independently verified official hash match for
every acquired fresh member. Dataset licensing and attribution still apply.

The final page must show the original input, baseline/candidate predictions,
same SVG truth and error pixels. It also reports all 20 image pairs, every
room/icon class, IoU/precision/recall and exact false-positive/missed pixel
counts. Higher, middle and lower changes are selected for illustration only
after all examples are evaluated; they never change sampling or aggregate scores.

## 6. Read the gate, uncertainty and full computation cost

The third-test gate requires both target IoUs to improve and all declared
precision/non-target budgets to pass. Failure retains baseline. A future pass
would describe this fixed subset and chosen profile, not establish population
reliability, physical wall topology or furniture-layout safety. No tuning on
this new test can be presented as a fresh unseen evaluation.

Aggregate scores pool pixel confusion counts. The 1,000 paired bootstrap
replicates resample the same image indices for both arms before computing the
pooled difference. Undefined denominators stay explicit. These intervals describe
subset variability; they do not account for all adaptive investigation choices.

The page verifies `timing.json`'s selection binding, the three fixed
development inputs (indices 0, 9, 19), alternating serial call order, individual
durations and recomputed medians/ratio. It displays full warm baseline versus
four-view candidate calls with the recorded scope and environment. The shared
CNN was warmed by one original-view prediction; the full candidate path was not
separately warmed. One measured call per arm on three inputs is a small timing
sample, not a latency guarantee.
Added-view component timings and decoding durations remain separately scoped.
Without `timing.json`, independent full-call timing is labeled pending.

The actual [third-profile timing report](conservative_improvement/timing.json)
is available: median baseline call **3.773433 seconds**, median four-view
candidate call **18.621441 seconds**, a median-duration ratio of **4.934881×**.
This is the specified three-image serial comparison after shared-CNN warmup,
excluding ground
truth, polygon export, cache I/O and HTTP. It includes candidate four-view
inference, source/weight binding and decoding. Accuracy and timing are separate
measurements on different defined subsets. These timing results do not establish
a general latency guarantee.

## Reproduce without changing frozen evidence

The accepted profile is enabled in the optional application service and used
for the three refreshed precomputed HTML samples. `RoomPlannerBaseline.html`
and `dist/data/floorplans_baseline.json` preserve the original static application.
The [actual three-image refresh](conservative_improvement/demo_refresh.json)
records image/SVG and class-mask PNG hashes; these three historical demos are
smoke tests, separate from the independent 20-image performance test.

A separate post-inference [polygon cleanup](conservative_improvement/geometry_cleanup.json)
normalizes invalid contours with GEOS `make_valid`, retaining positive-area
parts and holes. All five groups contain 23 invalid input regions (including
one window outside the collision oracle's four groups), and zero after cleanup.
Eighteen regions split into 24 additional polygon parts; no whole region was
dropped. Thirteen non-polygon line fragments were discarded explicitly. No
actual coordinates needed clipping. Mask PNGs, checkpoint, profile and pixel
metrics remain unchanged. The exact
[pre-cleanup manifest](conservative_improvement/floorplans_before_cleanup.json)
matches the refresh hash; the separate cleanup report binds the delivered
manifest and all three transformation/application source files.

The independent [post-cleanup layout oracle](conservative_improvement/layout_oracle.json)
checked 12 returned layouts (nine actual predicted-plan alternatives and three
synthetic-reference alternatives), plus 167 continuous 0.5 m route corridors,
without recorded furniture/corridor violations. It now needs zero invalid-region
repairs. Actual image width 10 m is an assumed test calibration, not measured truth.
These checks concern feasibility conditional on model geometry, not furnished
ground-truth quality or physical safety. Earlier uncleaned layout/oracle records
remain in the same directory under `*_before_cleanup.json`.

To rerun the vector stage on the delivered manifest without neural inference,
`python -m floorplan_backend.geometry_cleanup` verifies an identical frozen
record and makes no changes. For fresh sample generation, the service and demo
builder apply the same cleanup immediately after the unchanged contour exporter.
`python scripts/build_standalone.py` repackages the current manifest. Recheck
new actual layouts without overwriting historical records:

```text
node scripts/validate_layouts.cjs docs/conservative_improvement/layouts.json
python scripts/check_refined_layouts.py
```

Opening the finished `ConservativeComparison.html` requires no model, account,
API key, package installation or additional download. Its images, styles and
JavaScript are embedded. Reproducing the Python experiment is separate and
requires the repository's documented environment and official checkpoint.

Restore the exact recorded assets without rewriting the frozen plans:

```text
python scripts/acquire_frozen_recognition.py --manifest docs/conservative_improvement/manifest.json
```

To rerun the same fixed test, first copy the six frozen input/selection JSON
files into a **new** report directory. For example, from the repository root
in PowerShell:

```powershell
$reproDirectory = 'docs/conservative_reproduction'
if (Test-Path -LiteralPath $reproDirectory) { throw 'Choose an unused report directory.' }
New-Item -ItemType Directory -Path $reproDirectory | Out-Null
foreach ($name in 'development_manifest.json','test_plan.json','manifest.json','protocol.json','development_grid.json','selection.json') {
    Copy-Item -LiteralPath (Join-Path 'docs/conservative_improvement' $name) -Destination $reproDirectory
}
python -m floorplan_backend.conservative_evaluation test --directory docs/conservative_reproduction
python -m floorplan_backend.time_rotation --directory docs/conservative_reproduction
python scripts/build_conservative_comparison.py --directory docs/conservative_reproduction --output ConservativeReproduction.html
```

These commands restore/reuse the exact frozen selection and run the fixed test;
they do not call a plan-preparation script or overwrite the original reports.
Inference timing can vary between runs. The report builder rejects missing or
inconsistent evidence and does not run inference or choose a profile itself.
The team writes its own course slides; this is not a generated presentation.
