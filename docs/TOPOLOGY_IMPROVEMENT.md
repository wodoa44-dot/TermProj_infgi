# Diagnose the ensemble loss and preserve drawing structure

Open the self-contained [step-by-step comparison](https://wodoa44-dot.github.io/TermProj_infgi/TopologyComparison.html)
or [Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html).
The app now offers previous fusion, improved contour/topology fusion and a
genuinely independent HAWP-only overlay. All browser assets are embedded.

**The old ensemble loss is largely recovered and common junction F1 improves.
Centerline F1 remains below the stronger established semantic decoder, so the
new geometry is not promoted.** The original promotion thresholds are retained.

## 1. Diagnose the actual failure before adding another model

The controlled development ablation uses the same 20 original PNGs, official
SVG labels, model-output caches and old selected thresholds (0.40 / 0.85).
The old sources and reports remain unchanged in `structure_improvement`.

| Development, 20 images | Wall IoU | Centerline F1 | Junction F1 |
| --- | ---: | ---: | ---: |
| Established semantic result | 0.759810 | 0.959260 | 0.404186 |
| Old constant-width vector reconstruction only | 0.750616 | 0.956993 | 0.344289 |
| Old bracketed gap filling only | 0.759881 | 0.959280 | 0.409044 |
| Old CubiCasa junction fusion | 0.750787 | 0.957320 | 0.354340 |
| Old CubiCasa + HAWP ensemble | 0.750420 | 0.957303 | 0.359937 |

Most loss already occurs in the decoder shared with the CubiCasa-only arm.
The extra HAWP branch contributes a much smaller additional decrease; blaming
the entire loss on having two models would be unsupported. The constant-width
step removes 47,637 true Wall pixels and adds 54,463 false Wall pixels on these
development images. The full old ensemble removes 46,992 true pixels and adds
58,335 false pixels. Local width changes and junction/cap reconstruction can
damage useful semantic geometry. Raw HAWP strokes include symbols, furniture
and lettering; pulling endpoints to nearby typed points can create wrong links.
The latter mechanisms are plausible explanations, while the stage ablation
directly isolates the width-replacement loss.

All 100 diagnostic rows and pixel attributions are in
[diagnosis.json](structure_v2/diagnosis.json). Diagnostic decode-time placeholders
are zero because that experiment measures stage accuracy, not speed. Actual
decode timings are retained in the main development/regression runs.

## 2. Change the structural decoder, keeping neural inputs controlled

The two real pretrained architectures, source commits, strict checkpoint loads,
hashes, tensor shapes and licenses are unchanged; see
[model provenance](structure_improvement/models.json) and the
[previous architecture analysis](STRUCTURE_RECOGNITION.md). There is no new
training, fine-tuning, fusion network or backbone claim.

1. Retain the original semantic contour and variable local wall widths. Remove
   the old whole-corridor constant-width replacement.
2. Keep supported CubiCasa oriented-junction lines and protect predicted
   openings plus the original wall pixels near typed junctions.
3. In the ensemble, preserve HAWP's original endpoints. Require score >= 0.5,
   length >= 12 work pixels, at least 85% semantic support, <=12-degree
   direction disagreement with an overlapping supported line, and local
   centerline proximity. Do not attach arbitrary nearest endpoint anchors.
4. Fill only short observed gaps with three occupied samples on both sides,
   compatible side thickness, actual nearby dark drawing support and no
   predicted-opening overlap. Gap bounds {3,6} are development choices.
5. Remove only unsupported components of at most 16 work pixels, protecting
   learned-line corridors, typed points and opening neighborhoods. Small true
   strokes can also be removed; this is the remaining measured trade-off.
6. Also test an optional one-pixel axial boundary cleanup. Its guard checks
   complete component correspondence both ways and background connectivity.
   Equal component counts alone cannot hide a merge plus a split. This option
   was **not selected** for either final arm. Gap repairs may intentionally join
   components and speck removal deletes components, so the selected decoder
   does not claim complete topology invariance or correctness of missing doors.

The unchanged CNN inputs are CubiCasa max-side 768 / four-view semantics with
first-view learned junctions, and HAWP grayscale 512-square. Aspect distortion,
finite resolution and generic HAWP training data remain controlled limitations.
No room-function furniture recommendation is added.

## 3. Evaluate HAWP entirely on its own

`decode_hawp_only` accepts only HAWP lines/scores and image/grid dimensions.
It reads no CubiCasa label, junction, opening, checkpoint or annotation.
`python -m floorplan_backend.hawp_only` also runs only the HAWP neural model.
An actual test forbids CubiCasa entry points and still executes the complete
HAWP checkpoint successfully. Fresh standalone inference on planner sample 01
returns 515 lines (2.078 s model-forward scope; loading excluded). The raw fresh
record is [hawp_only_actual.json](structure_v2/hawp_only_actual.json).

HAWP predicts generic line segments, not semantic Wall labels or thickness.
Its common centerline/junction metrics retain all strokes. A fixed three-pixel
work-grid raster provides an explicitly labeled **Wall-IoU proxy**, rather than
a native wall-segmentation score. HAWP-only has no Door/Window predictions and
cannot substitute for semantic obstacles. Development evaluates score cutoffs
0.05, 0.50 and 0.90; 0.05 wins the declared structural ranking. Consequently the
raw and selected HAWP-only outputs are identical here, and both stay recorded.

## 4. Freeze selection, then compare the same test images

The [protocol](structure_v2/protocol.json) and decoder were committed before the
development grid. All 300 rows (20 images x 15 configurations) remain public.
The [selection](structure_v2/selection.json) binds the development result,
diagnosis, image manifest, protocol and all inference/evaluation sources before
regression. Junction-only chooses gap 3 / cleanup false; the ensemble chooses
gap 6 / cleanup false. No test-based profile reselection occurs.

The following 20 test images appeared in the earlier recognition study. This
is **reused-test regression, not a new unseen benchmark**. The seven-arm run
retains all 140 rows, including all HAWP false positives and all per-image losses.
Historical baseline/old-fusion metrics reproduce exactly under the same scorer.

| Reused-test regression, 20 images | Wall IoU | Centerline F1 | Junction F1 |
| --- | ---: | ---: | ---: |
| Established semantic decoder | 0.744911 | 0.961998 | 0.508348 |
| Previous CubiCasa junction fusion | 0.735768 | 0.956108 | 0.434626 |
| Previous CubiCasa + HAWP | 0.735719 | 0.955677 | 0.436523 |
| HAWP only, raw and selected (IoU proxy) | 0.249100 | 0.647073 | 0.191531 |
| Improved CubiCasa, selected profile | 0.744959 | 0.960666 | 0.527204 |
| Improved CubiCasa + HAWP, selected profile | 0.744995 | 0.960685 | 0.529011 |

Wall IoU pools original-resolution intersections/unions for class 2. The common
skeleton uses Wall/Railing masks on the same work grid. Structural scores average
images; all predictions/truth remain in one-to-one junction denominators.
These junction scores measure degree changes in the rendered masks, **not
calibrated accuracy of raw typed neural heatmap peaks**. The full 0.5%, 1%, 2%
diagonal tolerances, precision/recall and matched-node pair denominators remain
in [regression.json](structure_v2/regression.json).

Compared with the previous ensemble, the new ensemble raises Wall IoU by
0.009276 and common junction F1 by 0.092488. Compared with the stronger semantic
baseline, junction F1 improves on 14 images, ties on 6 and drops on none; mean
gain is 0.020663. Centerline F1 instead drops on 10, ties on 5 and improves on 5,
with a mean delta of -0.001313. The tiny pooled Wall-IoU increase is not strong
evidence of broad improvement: its descriptive paired mean-image interval
includes zero. The paired 2000-resample, seed-2039 intervals describe this fixed
convenience subset, not unseen-population guarantees.

A separately declared **post-regression diagnostic** matches both models to the
same gap-6 / no-cleanup profile. It cannot change selection or release gates:

| Matched attribution, same 20 images | Wall IoU | Centerline F1 | Junction F1 |
| --- | ---: | ---: | ---: |
| CubiCasa topology without HAWP | 0.744961 | 0.960640 | 0.527833 |
| Same profile with HAWP | 0.744995 | 0.960685 | 0.529011 |
| Ensemble additions only | 0.745054 | 0.961967 | 0.510330 |
| Ensemble removals only | 0.744852 | 0.960716 | 0.526867 |

HAWP's incremental benefit is small at matched settings. Much of the junction
gain and centerline loss comes from removing small components. The new ensemble
admits 263 HAWP **evidence proposals**, not 263 verified recovered walls. Spurious
matched-node connection pairs drop from the old ensemble's 388 to 0; missed
pairs are 446 versus baseline 535. Pair counts cover matched nodes, not all
possible graph edges. All 200 attribution rows remain in
[edit_ablation.json](structure_v2/edit_ablation.json), with its declaration and
source/selection bindings.

The original +0.005 centerline-gain deployment gate still fails in development
and regression. Door/Window masks remain unchanged, new Wall pixels inside
predicted openings remain zero, and exported polygons are valid. The source-bound
[decision](structure_v2/decision.json) is therefore `promotedMethod: null`.
The baseline sample polygons and optimizer are preserved; new evidence is
inspectable, and candidate application stays disabled.

## 5. Run and reproduce

Open `RoomPlanner.html` or `TopologyComparison.html` directly after cloning.
No browser dependency/model download, account or API key is needed. Select
**Show neural line evidence**, then choose the previous, improved or HAWP-only
branch. The left settings pane still scrolls independently on wide screens.

For fresh independent HAWP inference, prepare the documented Python environment:

```text
python scripts/prepare_structure_assets.py
python -m floorplan_backend.hawp_only --image dist/data/floorplan/cubicasa_01.png --output .cache/my-hawp-lines.json
```

The first command explicitly downloads the verified official HAWP checkpoint;
it is not required by the static HTML. No CubiCasa checkpoint is needed for the
HAWP-only command. For optional two-model upload analysis:

```text
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python dev_server.py
```

Open localhost:3000 and enable **Include line models in uploaded-image analysis**.
The app sends `POST /api/floorplan/analyze?include_structure=true&structure_version=2`.
Version 1 and the default semantic API remain available. New-image uploads are
temporary; no physical scale is invented. There is no public Python inference
host on GitHub Pages. No new Python package is required by this increment.

Restore exact licensed evaluation images/SVGs and repeat the published choice:

```text
python scripts/acquire_frozen_recognition.py --manifest docs/structure_v2/manifest.json
python -m floorplan_backend.evaluate_topology --partition holdout --output docs/structure_v2/reproduction.json
```

The runner refuses existing outputs. Independent development repetition uses a
fresh directory; the regression command above continues to use the published
root selection, rather than silently selecting from that new run:

```text
python -m floorplan_backend.evaluate_topology --partition development --output docs/structure_v2/reproduction/development.json
python scripts/build_topology_artifacts.py
python scripts/build_topology_comparison.py
python scripts/build_standalone.py
python -m pytest -q --ignore=tests/test_commit_roles.py
```

Cache reuse is explicit and bound to original image bytes, neural source bytes
and saved-array hashes. Forty fresh model forwards are not claimed by cached
decoder evaluation. Actual independent HAWP and real version-2 two-model API
tests do execute the weights. Evaluation and image acquisition are optional
developer operations; the browser artifacts contain their real demo results.

Validation completed with **223 Python checks passed, 1 skipped**, one existing
Starlette/httpx deprecation warning, and all ten JavaScript geometry/navigation/
restore/operation suites passing. Browser checks observed HAWP-only and improved
overlays, SVG truth and edit layers, disabled application, independent sidebar
scrolling, and three measured-room layouts with a 0.60 m walking requirement.
That manual room has no Wall/Door regions and labels those checks unavailable.
See [validation.json](structure_v2/validation.json) for artifact identities and
the exact observations. No course presentation slides are generated.

Public GitHub Pages delivery also passed: nine canonical resources returned
HTTP 200 and matched local/committed bytes exactly. Public browser interaction
confirmed the cause/HAWP-only report and both app evidence branches, with empty
error logs and rejected geometry still disabled. The release identity, hashes
and observations are in [public_delivery.json](structure_v2/public_delivery.json).
