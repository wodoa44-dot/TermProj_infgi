# Learned floorplan lines, junctions and a real pretrained ensemble

This increment addresses drawing recognition: endpoints, typed junctions,
connected wall lines, thickness and openings. Room-function furniture
recommendation is deferred. Open the self-contained
[architecture and comparison](https://wodoa44-dot.github.io/TermProj_infgi/StructureComparison.html)
or enable **Show neural line evidence** in
[Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html).

**The implemented candidate reconstructions are not promoted.** They reduced
the measured Wall/structural scores. The established planner geometry remains
active, and the unsuccessful actual predictions remain inspectable.

## 1. Actual architectures and pretrained outputs

| Branch | Actual input and network | Actual output used |
| --- | --- | --- |
| CubiCasa5K | Existing RGB normalization and longest-side 768; 17,354,456-parameter residual hourglass, original source/checkpoint unchanged | Existing room/icon semantics plus 13 typed Wall-junction and four opening-endpoint heatmaps |
| HAWPv3 ImageNet | Official grayscale 512x512 [0,1] input; 11,730,496-parameter two-stack hourglass | Attraction-field segment proposals, junction matching and learned line-verification scores |

CubiCasa has 44 outputs: 21 heatmaps, 12 room logits and 11 icon logits. The
established semantic wrapper leaves its geometric heatmaps unused. A temporary
forward hook now captures them from the **first shared forward** of the existing
four-view inference. There is no additional CubiCasa pass. The four icon-corner
channels at indices 17:21 remain unused by this structural decoder.

The second model is an actual separately pretrained HAWPv3 checkpoint, not a
synthetic edge map or another name for the first CNN. Its ImageNet training
domain includes generic imagery rather than labeled CubiCasa floorplans.
Generic detected lines can belong to lettering, furniture or drawing symbols.

The real [model inspection](structure_improvement/hawp_inspection.json) observed
two `[1,9,128,128]` output stacks and `[1,256,128,128]` backbone features from
`[1,1,512,512]`. The inspected image produced 515 retained generic lines.
The sampled line verifier received `[1192,496]`, produced `[1192,1024]` features
and `[1192,2]` logits. These are observed shapes, not an accuracy benchmark.

Both sources, hashes, actual parameter counts, checkpoint URLs and license
scope are recorded in [models.json](structure_improvement/models.json).
The HAWP checkpoint is 47,315,279 bytes; its official MD5 and measured SHA256
were verified. The inference-only source subset retains the numerical methods,
omits the unused training CUDA encoder/registry, and loads the **complete state
with `strict=True`**. It introduces no new runtime Python package. Source-level
port details and per-file hashes are in the vendored `provenance.json`.
Weights are not committed. The upstream temporary junction-score variable is
overwritten during matching, so the wrapper exposes verified line scores and
does not invent HAWP junction confidences.

## 2. Structural readout and late evidence fusion

The same original image, selected four-view semantic decoder and official
CubiCasa weights are shared by all comparison arms:

1. **Baseline:** established semantic masks and cleaned contour geometry.
2. **Junction fusion:** direction-compatible Wall heatmap peaks form line
   proposals through the authors' reconstruction algorithm. The selected
   semantic labels supply Wall support. No retraining occurs.
3. **Two-model ensemble:** independent HAWP segments require two nearby typed
   CubiCasa endpoint anchors, sufficient Wall-region support and nonduplication.
4. **Vector reconstruction:** median perpendicular foreground runs estimate
   local width. Supported wall strips are reconstructed; unmodeled regions
   retain the semantic result. Short gaps require observed wall on both sides.
5. **Opening protection:** the entire Door/Window mask stays unchanged; a local
   margin and learned opening endpoints also protect candidate repairs.

This is an explicit geometric decoder and output-level ensemble. It is not
a trained fusion network or a new backbone. Original wall thickness need not be
uniform, and reconstructed strips can create slivers or harmful connections.
The authors' CubiCasa point matching includes Manhattan alignment; arbitrary
rotated/curved plans are not established by this experiment.

## 3. Fixed data, source bindings and evaluation

The [protocol](structure_improvement/protocol.json) and
[manifest](structure_improvement/manifest.json) were recorded before the grid.
Twenty official validation images form development. Parameters are chosen from
`junction_threshold = {0.25,0.40,0.55}` and
`line_support = {0.55,0.70,0.85}` independently for each candidate arm.
`dev_01` was inspected during implementation. Development is not a holdout.

All 380 development rows (20 images x 19 baseline/candidate configurations) are
retained. The selected source/parameter record was frozen before the separate
20-image, 60-row regression. Those images were used in the earlier recognition
study, so this is **reused-test regression, not a newly unseen benchmark**.
Neither source changes nor test-based parameter reselection are permitted by
the runner's hash chain. Both arms selected 0.40 / 0.85, despite failing the
development promotion gates; the subsequent regression diagnoses those failures.

Wall IoU sums full original-resolution pixel intersections and unions. Every
method uses the same skeletonizer on a common work grid for centerline and
degree-change junction metrics. One-to-one point matching penalizes duplicate
detections and omissions. Results retain 0.5%, 1% and 2% image-diagonal tolerances;
the table uses 1%. Structural F1 values average images. Matched-node connectivity
counts have their own matched-node-pair denominators and are not full edge F1.
These are metrics of the **rendered Wall structure**, not direct calibrated
accuracy of every raw junction-heatmap peak.

## 4. Actual results and release decision

| Separate reused-test measurement, 20 images | Established decoder | Junction fusion | HAWP ensemble |
| --- | ---: | ---: | ---: |
| Original-resolution Wall IoU | 0.744911 | 0.735768 | 0.735719 |
| Mean common centerline F1 | 0.961998 | 0.956108 | 0.955677 |
| Mean common junction F1 | 0.508348 | 0.434626 | 0.436523 |
| Matched-node spurious connection pairs | 0 | 0 | 388 |
| Matched-node missed connection pairs | 535 | 800 | 787 |
| New Wall pixels inside predicted openings | 0 | 0 | 0 |
| Changed Door/Window masks | 0 | 0 | 0 |
| Accepted HAWP contributions | 0 | 0 | 31 |
| Invalid exported polygon regions | 0 | 0 | 0 |

The predeclared release gates require Wall IoU loss no worse than 0.003,
centerline F1 gain of at least 0.005, junction F1 loss no worse than 0.01,
opening preservation and valid geometry. Both candidates fail the first three
conditions on both development and regression. Better-looking straight lines,
extra neural detections and valid polygons do not establish improved recognition.

The source-bound [decision](structure_improvement/decision.json) therefore has
`promotedMethod: null`. Existing sample geometry and the baseline inference
modules are preserved byte-for-byte. The separate structural manifest provides
actual overlays on the three existing planner examples. The app's candidate
application control is disabled. Optional live analysis returns established
geometry plus clearly labeled inspection-only evidence. Furniture search,
reviewed Door operations, front access, locks and the left independent settings
scroll remain available.

Observed inference component durations and actual decoder calls are retained
per image. Model loading, acquisition, export and SVG scoring have different
scopes; this is not an isolated equal-compute speed benchmark. HAWP adds another
forward. New-image analysis can take substantially longer than opening cached
browser samples. No public neural inference host is claimed.

## 5. Run and reproduce

Browser users open `RoomPlanner.html`, `StructureComparison.html` or the public
URLs directly. All required browser assets and actual sample predictions are
embedded. No ChatGPT account, API key, package/model download or Python runtime
is needed for that path. Neural inference on a new image uses optional local
Python setup with the repository requirements:

```text
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python dev_server.py
```

Open `http://127.0.0.1:3000`, enable **Include line models in uploaded-image
analysis**, then analyze an uploaded raster plan. The optional API is
`POST /api/floorplan/analyze?include_structure=true`. Its default remains the
established semantic route. Uploads are temporary and deleted after inference.

Restore exact licensed evaluation members from the documented public transport;
every PNG/SVG is checked against the frozen original SHA256:

```text
python scripts/acquire_frozen_recognition.py --manifest docs/structure_improvement/manifest.json
python -m floorplan_backend.evaluate_structure --partition holdout --output docs/structure_improvement/reproduction.json
```

The second command repeats the **published frozen selection**, not a new model
search. It refuses existing output files. To independently repeat development,
use a fresh output directory; this writes a separate development report and
selection without replacing the published records:

```text
python -m floorplan_backend.evaluate_structure --partition development --output docs/structure_improvement/reproduction/development.json
python scripts/inspect_structure_model.py
python scripts/build_structure_artifacts.py
python scripts/build_structure_comparison.py
python scripts/build_standalone.py
python -m pytest -q --ignore=tests/test_commit_roles.py
```

Model-output caches are local, source/image-bound and ignored by Git. Reusing a
cache is labeled; it is not reported as a fresh neural forward. Report packaging
verifies source, input and result links. The preserved previous complete app is
`RoomPlannerBeforeStructure.html`. The original sample-manifest SHA256 remains
`28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0`.

Known limits include generic HAWP training data, hard cardinal junction matching,
512-square aspect distortion, finite resolution, heuristic width/repair rules,
unvalidated missing openings and unknown hinges. A future candidate needs a
better-supported structural decoder or floorplan-specific training evidence and
another frozen evaluation; adding more model outputs alone is insufficient.
The unsuccessful experiment is preserved rather than presented as an improvement.
No course presentation slides are generated.

Final validation: **208 Python checks passed, 1 skipped**, with one existing
Starlette/httpx deprecation warning in 123.33 s. Actual full-checkpoint HAWP
inference and real two-model upload API tests ran successfully. All ten existing
JavaScript geometry/navigation/restore/operation suites passed. Browser checks
observed actual sample overlays, the image/layer/truth controls, disabled
candidate application, three manual-room layouts with two configured fronts
and a 0.60 m walking requirement, plus independent left-pane scrolling. The
manual room explicitly has no Wall/Door geometry, so its missing checks remain
labeled rather than claimed as passed. Full details and current artifact hashes
are in [validation.json](structure_improvement/validation.json).

Public delivery was also verified after the successful GitHub Pages release:
eight canonical public resources returned HTTP 200 and exactly matched the
committed bytes. The public app and report were then checked in a browser,
including the real sample evidence overlay, failed promotion gates, disabled
geometry application, independent left-pane scrolling and empty error logs.
These delivery observations are recorded in
[public_delivery.json](structure_improvement/public_delivery.json); they do not
claim that GitHub Pages hosts Python or performs fresh neural inference.
