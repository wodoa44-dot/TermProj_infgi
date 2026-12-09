# Room Planner

EF2039 AI Model to User Application: final CubiCasa5K + HAWPv3 floorplan
recognition, measured furniture editing and constrained automatic arrangement.

**First time using the app? [Read the step-by-step user guide](USER_GUIDE.md).**

## Open without installation

- [Use the completed graph-driven Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraph.html).
  Refined connected wall edges now drive actual furniture collisions, front-use
  spaces and full-width walking paths. The same3 drawings/3 seeds return27/27
  four-item layouts; independent checks against the common updated predicted
  geometry improve18/27→27/27. Both versions passed their own supplied geometry.
  Mean search rises1.90s→3.71s; known-plan scale is explicitly assumed, and real
  door hinges remain user-reviewed. Desktop settings scroll, preview/application,
  interactive3D and save/export remain. Earlier planner saves use a separate key.
  [All paired layouts and limitations](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraphComparison.html)
  · [Actual inference, verification and reproduction](docs/graph_planner_integration/RUNNING.md).

- [Use the refined junction heatmap for actual wall graph restoration](https://wodoa44-dot.github.io/TermProj_infgi/WallGraphIntegration.html).
  The same reused test20 changes Wall IoU76.1498%→76.1634%, with unchanged
  neural point F1 at73.69%. Actual vector centerline F1 changes1.90%→84.04%;
  the matched official-point control reaches81.22%. These are vector edges,
  separate from the already strong wall-mask centerline. All23 scans, real
  nodes/edges and zero/shift interventions are embedded. Original3 mean wall
  IoU has a tiny−0.000285pp decline, explicitly retained. No new neural training
  occurs; all earlier models and default planners remain available.
  [Frozen protocol, actual verification and reproduction](docs/wall_graph_integration/RUNNING.md).

- [Keep v2 walls and inspect the refined junction heatmap](https://wodoa44-dot.github.io/TermProj_infgi/WallPointRefinement.html).
  On the same reused test20, final Wall IoU stays76.15% with identical full
  room/icon pixels, while native junction F1 improves from the pretrained
  reference68.26% to73.69%. The independent point branch does not edit the wall
  decoder. All23 scans, six visual comparisons and12 measured arms are embedded;
  the settings column scrolls independently. Every earlier model stays available.
  [Training, exact public weights, actual validation and reproduction](docs/wall_point_refinement/RUNNING.md).

- [Inspect the junction-supervision and final HAWP-line repair](https://wodoa44-dot.github.io/TermProj_infgi/JunctionRepair.html).
  All23 scans,10 visual arms,16 measured arms and native probability maps are
  embedded in one offline HTML with an independently scrolling settings column.
  On the reused test20, HAWP verified centerline changes57.09%→66.64% and its
  direct learned junction head2.43%→27.71%. The integrated final lines still
  use official proposals; an equally integrated old-weight control is shown.
  Fusion head recovery has small geometry tradeoffs. Every old model and the
  default planner remain unchanged.
  [Actual training, compact weights and reproducibility](docs/junction_repair/RUNNING.md).

- [Compare strict CNN-only and HAWP-only training](https://wodoa44-dot.github.io/TermProj_infgi/ModelAblation.html).
  All23 scans and11 comparison outputs are embedded, including the full HAWP
  sparse path and all measured regressions. Existing models remain available.
  Common raw structural metrics and historical graph-decoded results are separate.
  [Training, exact weight restoration and reproduction](docs/single_model_ablation/RUNNING.md).

- [Compare the native-data repair, original3 and fresh20](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerAdaptation.html).
  Same-pixel branch ablations, original SVG truth, all regressions and uncertainty.
  Original3 mean Wall IoU: reference77.33%, v1=70.19%, v2=76.76%.
  Fresh20: reference75.62%, v1=71.45%, v2=76.15%. The reference gap on original3
  remains; the small fresh20 gain does not establish general superiority.
- [Use the native-data trained v2 preview](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerAdapted.html).
  The validation-selected anchored joint-epoch6 weights are committed in
  assets/adaptation_v2. Embedded samples and layout search need no downloads.
  Independent left-settings scrolling and explicit preview/application remain.
  [Reproduction and measured limits](docs/adaptation_v2/RUNNING.md).

- [Use the preserved trained v1 planner preview](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerLearned.html).
  Actual joint-head/Gate predictions drive its walls, editing and arrangement
  checks. All assets are embedded. The preview shares the clarified controls
  with the reference app: **You control** → **AI detection** → **Layout suggestions**.
  Suggestions only change your furniture after **Apply to my layout**.
  The trained pilot has lower Wall IoU on the three original-resolution demos;
  both versions and all measured regressions remain available.


- [Compare the actual learned Gate and joint-head pilot](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerTraining.html).
  All 20 test scans and 60 outputs are embedded; no extra runtime download.
  See [recorded results and GPU reproduction](docs/gate_learning/RUNNING.md).
  The main planner retains the pretrained selection. The separate trained
  preview is available for hands-on comparison; it is not an accuracy promotion.


- [Run Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html).
- [Open the frozen pretrained reference](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerPretrained.html).
  The `pretrained-baseline-v1` Git tag preserves the source, official weight
  identities and rule-based ensemble before any additional training or learned
  Gate. Its embedded samples work without downloads. The fixed manifest is
  `docs/pretrained_baseline_v1.json`. For new-image comparisons, run this tagged
  source as a separate model service: an independently connected service is
  not frozen by an HTML snapshot.
- [Inspect short-wall recovery with unchanged junction scores](https://wodoa44-dot.github.io/TermProj_infgi/FragmentComparison.html).
- [Inspect ensemble loss diagnosis, topology repair and HAWP alone](https://wodoa44-dot.github.io/TermProj_infgi/TopologyComparison.html).
- [Inspect line/junction architectures and the actual pretrained ensemble](https://wodoa44-dot.github.io/TermProj_infgi/StructureComparison.html).
- [Inspect the floorplan-aware operation-space comparison](https://wodoa44-dot.github.io/TermProj_infgi/OperationSpaceComparison.html).
- [Follow the complete model-to-application framework](https://wodoa44-dot.github.io/TermProj_infgi/Framework.html).
- [Inspect the furniture-access repair](https://wodoa44-dot.github.io/TermProj_infgi/FurnitureAccessComparison.html).
- Open **RoomPlanner.html** after cloning. Sample images, predicted geometry,
  layout search and required browser libraries are embedded. No ChatGPT login,
  API key, Python, npm or separate asset download is required for browser use.
- All three bundled plans now use the final graph-guarded ensemble walls for
  the overlay, collision checks, automatic arrangements and saved layouts.
  These are actual precomputed predictions; GitHub Pages does not run the CNNs.
- `Fieldwork.html` and the root index redirect to the same Room Planner.
- `dist/index.html` is the multi-file application. All its assets are in Git.

The current project contains Room Planner only. Prior development remains in
Git history; historical files are not copied into the current application.

## Workflow

1. Choose one of three real final-model predictions, upload a floorplan, or create
   a rectangular room from measured dimensions.
2. Calibrate two points against a known length. Physical scale is never guessed.
   Correct rooms, walls, door-clearance areas, windows and fixed fixtures.
3. Review each known Door swing by marking its hinge and closed leaf tip,
   then enter the signed opening angle, reserve margin and leaf thickness.
   Select the physical entrance/reference when known. Unreviewed swings stay
   explicitly unknown; the CNN does not infer hinges or the entrance.
4. Add furniture and edit dimensions, copies, assigned room, allowed rotation,
   front edge, front-use width/depth and placement preference. Lock a reviewed
   item's position and rotation to keep it fixed while arranging other items.
5. Generate up to three distinct candidate alternatives: space, circulation and
   balance. Hard constraints exclude room holes/exterior, walls, doors, fixed
   fixtures and furniture collisions. Walking BFS checks full-width squares
   and swept edge rectangles in the room/door polygon union. Reviewed swings
   reserve furniture-free floor; the fully open leaf blocks walking. A complete
   reachable walking square must fit inside each configured front-use rectangle.
6. Preview a suggestion as a teal overlay. Your current furniture stays in
   place until you choose **Apply to my layout**; previews are excluded from
   saved layouts and exported SVG. Review scores, walking routes and unplaced
   requests. A bounded search may
   find fewer alternatives; this is not a proof of infeasibility.
7. Edit/rearrange, orbit/zoom the projected 3D view, save/load locally, restore
   exported JSON, or export self-contained 2D SVG. Generated scores and
   unplaced requests are retained in saved optimization records.

Supported English grammar: `desk near window; bed in bedroom; keep 0.6 m walkway`.
Preferences: `near window`, `against wall`, `centered`. Unsupported clauses are
reported. This explicit parser is not an LLM/VLM. Furniture heights are
illustrative. Predicted geometry, scale and operation dimensions require review.
New furniture has editable front-use defaults; these are design assumptions,
not ergonomic standards. Older items without configured fronts retain labeled
any-side access. On wide screens, the left settings pane scrolls independently
while the plan stays in view. Narrow screens retain normal page scrolling.

To retain a preferred position, select the item and enable **Lock position and
rotation**. Generate arrangements again to place the remaining furniture around
it. Invalid locked positions stop generation with a reason; they are never
silently moved or dropped. Dimensions remain editable and may require another
placement check. Copies start unlocked. Windows and fixed fixtures are shown in
the plan-area overlay; fixtures block both furniture and walking routes.
Changing geometry, scale, furniture or requirements invalidates previous
arrangement scores and application buttons until arrangements are generated again.

## Actual model and evidence

The final project selection is active in the public HTML. It accepts the
recorded centerline/junction trade-off; the historical experimental gates remain
unmet and their records are preserved. Other evidence branches remain comparison
views. The original semantic manifest is retained for reproducible comparisons;
the running app reads `dist/data/final_samples.json`.

For new-image inference, the browser explicitly requests `model_profile=final`
from an optional prepared Python service. Both official checkpoints are required.
Uploaded images remain manual until that service returns actual predictions.
The self-contained samples and layout search need no service or downloads.

### Previous structural-recognition experiment: preserved, not promoted

The current focus is recognizing the drawing's lines, junctions and openings.
Room-function furniture recommendation is deferred. The existing CubiCasa
Wall-junction/opening-endpoint head is now connected to a structural decoder,
and an actual separate pretrained HAWPv3 line model supplies ensemble evidence.
The [architecture/output/result viewer](https://wodoa44-dot.github.io/TermProj_infgi/StructureComparison.html)
embeds all 20 regression examples, two real model architectures, observed
tensor shapes, original-image overlays, SVG truth and every release gate.

Twenty development images selected parameters before a separate twenty-image
reused-test regression. Those first candidates reduced measured accuracy:

| Reused-test result | Established semantic decoder | Junction fusion | HAWP ensemble |
| --- | ---: | ---: | ---: |
| Wall IoU | 0.744911 | 0.735768 | 0.735719 |
| Mean common centerline F1 | 0.961998 | 0.956108 | 0.955677 |
| Mean common junction F1 | 0.508348 | 0.434626 | 0.436523 |

Both candidates failed the predeclared development and regression gates.
Those first experimental branches remain comparison-only. Enable **Show neural
line evidence** to inspect their outputs. The app now starts with the separately
selected final graph-guarded walls; this does not change the failed historical
gates. Legacy API comparison profiles still retain their original behavior.
Browser samples require no additional download. New-image inference adds
`python scripts/prepare_structure_assets.py` to the optional Python setup.

The HAWP source is vendored with its MIT license and strict full-checkpoint
loading. Its official 47,315,279-byte checkpoint was verified and actually run
on CPU. The source, weights, domains, limits and exact reproduction are in
[STRUCTURE_RECOGNITION.md](docs/STRUCTURE_RECOGNITION.md). No new training,
backbone invention, unseen-benchmark result or positive accuracy gain was claimed
for that first experiment. The latest partial improvement and HAWP-only control
are reported separately in [TOPOLOGY_IMPROVEMENT.md](docs/TOPOLOGY_IMPROVEMENT.md).

### Established CubiCasa model analysis

Follow the actual input, preprocessing, network, masks, polygons and evaluation
in the standalone [model-analysis report](https://wodoa44-dot.github.io/TermProj_infgi/ModelAnalysis.html).
Its six learning stages include real tensor shapes, a class-metric inspector,
original/prediction/ground-truth/error comparisons and frozen evaluation evidence.
All report assets are embedded; it performs no live neural inference.

The original **CubiCasa5K hg_furukawa_original** source and official pretrained
checkpoint execute on CPU. Input is a normalized RGB tensor; the 44 output
channels contain 21 junction heatmaps, 12 room logits and 11 icon logits.
Masks become room/wall/door/window/fixture polygons in original-image pixels.
Furniture placement is downstream application geometry, not a model prediction.
No training, fine-tuning or generative VLM is claimed.

### Existing placement method: architectural anchors, operation spaces and circulation

The [interactive framework](https://wodoa44-dot.github.io/TermProj_infgi/Framework.html)
connects the actual CNN source/weights, tensors, reviewed JSON, room-Door approach
graph, candidate generation, hard checks and browser outputs. The graph exposes
semantic rooms and their usable Door approach ports from the same navigation
terminals used for circulation. It is a geometric representation, not a GNN.

Candidates now use meaningful room-boundary segments, inward normals,
wall-relative rotation and projected window anchors. Explicit room-function
priors prefer Bedroom for an unassigned bed and Living room for an unassigned
sofa. User room/rotation assignments win. Uniform grid proposals remain available.
Reviewed operation spaces and the existing full-width route checks reject
infeasible positions before final scoring and diversity selection.

The [actual three-arm report](https://wodoa44-dot.github.io/TermProj_infgi/OperationSpaceComparison.html)
separates the contribution of operation constraints from architectural proposals.
Fifteen known tasks (12 synthetic, 3 existing model predictions), three fixed
seeds and identical physical inputs produce 135 timed optimizer calls. Search
upper limits are equal; candidate spaces and compute differ. This is controlled
repair/ablation evidence, not an unseen floorplan benchmark.

| Actual repeated measurement | Previous any-side | Operations + grid | Operations + architectural anchors |
| --- | ---: | ---: | ---: |
| Independently operational / returned alternatives | 2/129 | 117/117 | 117/117 |
| Best returned / original requests across runs | 153/153 | 147/153 | 147/153 |
| Correct refusals of invalid/impossible case-seed runs | 0/6 | 6/6 | 6/6 |
| Mean wall-angle error in the angled-bedroom task | 23.00 degrees | 23.00 degrees | 2.56 degrees |
| Room-function preference matches / eligible returned items | 1/18 | 4/18 | 12/18 |
| Median optimizer duration | 0.805 s | 1.276 s | 1.607 s |

Every returned revised alternative passes independent footprint, swing,
front-use and open-leaf route checks. The six refused request instances belong
to deliberately invalid/impossible tasks; they remain in the denominator.
Architectural anchors improve the stated drawing objectives but do not increase
packing or functional completion over operation-constrained grid search here.
All three known model plans retain unknown hinges and an assumed test scale;
their CNN accuracy is unchanged. User-selected front dimensions and shared
front-use floor do not establish comfort, simultaneous use or accessibility.

- [Method, full measurements, limits and reproduction](docs/OPERATION_SPACE_IMPROVEMENT.md)
- [Source-to-framework map](docs/FRAMEWORK.md)
- [Complete independent measurements](docs/operation_space_improvement/comparison_v1/summary.json)
- [Frozen previous complete app](RoomPlannerBeforeOperation.html)

### Historical furniture access repair: two published exceptions resolved

The latest [standalone access walkthrough](https://wodoa44-dot.github.io/TermProj_infgi/FurnitureAccessComparison.html)
shows the two known failures, per-item independent routes, actual replacements
and every repeated result. [RoomPlannerBeforeAccess.html](RoomPlannerBeforeAccess.html)
preserves the previous complete app; `dist/optimizer-before-access.js` preserves
its exact measured source. Earlier experiments below remain historical records.

The app retains its 0.16 m proposal graph and hard wall/Door/fixture/furniture
constraints. Every complete candidate also receives a finer 0.10 m access check
before ranking and diversity selection. An unserved item excludes that complete
candidate, rather than removing the request or reducing walking width. Final
scores and displayed paths use this final graph. Manual edits and applying an
older saved alternative also receive the current access check.

The unchanged external GEOS evaluator rechecked all 18 previously inspected
tasks with the same three seeds: 54 pairs, 162 alternatives per method. This is
targeted repair and repeated regression, not a new unseen holdout. Dimensions,
requests, calibration, locks, walking width and 24/20/4 search limits are equal.

| Repeated comparison outcome | Previous | Revised |
| --- | ---: | ---: |
| Known exception: seed 2039, circulation alternative | 4/5 usable | 5/5 usable |
| Known exception: seed 2041, balance alternative | 2/5 usable | 5/5 usable |
| Independently feasible target-task alternatives | 7/9 | 9/9 |
| Access-failed alternatives across all tasks | 2/162 | 0/162 |
| Independently usable / returned furniture | 923/927 | 927/927 |
| Geometry / displayed-route errors | 0/0 | 0/0 |
| Median isolated optimizer duration | 1.748 s | 2.121 s |

Every target seed now has three independently feasible distinct alternatives
without dropping any of its five requests. All fixed Door tasks remain reached,
and no case/seed loses its best usable or nominal placement count. Both methods
leave nine oversized-request instances unplaced across returned alternatives:
927 returned items out of 936 original request instances. Full request
completion is not claimed. Maximum revised duration was 9.806 s, with no
errors or timeouts under the unchanged 15 s worker limit. Extra final checks
increase compute; equal search budgets do not imply equal cost.

That release's final app graph is bounded to 160 cells per axis, so very large plans can
use a larger actual step, which is displayed. Any reachable side counts as
furniture access; front-facing ergonomics, complete door swings and accessibility
compliance are not established. Three known real-image predictions and fifteen
synthetic tasks are reused; actual-image width 10 m remains an assumed test
calibration. CNN weights, original geometry and model accuracy are unchanged.

- [Repair method, limits and reproduction](docs/FURNITURE_ACCESS_IMPROVEMENT.md)
- [Exact paired access measurements](docs/furniture_access_improvement/regression/summary.json)

### Furniture arrangement improvement: controlled before/after comparison

Open the installation-free [arrangement walkthrough](https://wodoa44-dot.github.io/TermProj_infgi/ArrangementComparison.html).
Its six stages show identical inputs, collision checks, walking tasks, paired
overlays, all returned alternatives and actual measurements. The previous
published search is preserved in [RoomPlannerBeforeArrangement.html](RoomPlannerBeforeArrangement.html).

The revised search preserves footprint, lock and full-width walking constraints.
It evaluates fixed door-approach sets and shortest routes, keeps the original
walking-area denominator, and compares up to four feasible positions within the
same 20-trial/item and 24-restart benchmark limits. Identical-copy ID swaps do
not count as different arrangements. These are explicit geometry/search rules,
not a newly trained furniture model. Live UI searches use 18 restarts, so the
24-restart measurements below are a fixed benchmark rather than UI latency.

The final ten task holdouts use three fixed seeds each: one existing real-image
prediction and nine synthetic tasks, separate from eight development tasks.
Every pair shares geometry, scale, requests, dimensions, room assignments,
rotations, preferences, locks, walking width and search limits. An independent
GEOS oracle checks both methods on the same 0.10 m walking graph.

| Final task-holdout measurement | Previous search | Revised search |
| --- | ---: | ---: |
| Mean minimum fixed door-approach coverage | 73.1% | 100.0% |
| Mean matched door-route excess over empty-plan shortest distance | 3.35% | 0.10% |
| First-returned independently usable request completion | 87.5% | 97.5% |
| Mean independently feasible distinct alternatives | 2.63 | 2.93 |
| Geometry / displayed-route clearance errors | 0 / 0 | 0 / 0 |
| Median isolated optimizer time | 0.820 s | 1.600 s |

Door metrics use the frozen best-of-returned representative policy; the
first-returned completion is reported separately. Door detour decreased by
3.141% relative with no lost fixed door pairs. More candidate checks cost about
1.95 times the median runtime; equal upper limits do not imply equal work.
Maximum revised duration was 6.162 s under the unchanged 15 s bound.

Best usable completion remains 97.5%, including an oversized request that stays
unplaced. On the known predicted plan, two seeds return three candidates but
only two independently certified alternatives: one alternative serves 4/5 items
and another 2/5 under the common oracle, despite valid footprints and door
routes. The report shows these exceptions directly. App/common grid and access
tolerances differ; neither graph guarantees physical accessibility. Actual-plan
image width 10 m is an assumed test calibration. Users must correct scale and
unrecognized geometry.

The original development gate failed its 2% door-detour target. That failure
remains recorded. A separate practical door-approach policy was declared after
development and frozen before final test outputs; the unchanged candidate then
passed both the original held-out gate and that separate policy. No final-test
tuning is claimed.

- [Method, limitations and exact reproduction commands](docs/ARRANGEMENT_IMPROVEMENT.md)
- [Independent protocol and metric review](docs/ARRANGEMENT_PROTOCOL_REVIEW.md)
- [Final paired measurements](docs/arrangement_improvement/holdout/summary.json)
- [Delivery checks](docs/ARRANGEMENT_DELIVERY_2026_12_06.md)

### Wall and Door improvement: paired evidence

Open the standalone [before/after recognition walkthrough](https://wodoa44-dot.github.io/TermProj_infgi/ConservativeComparison.html).
It explains fixed inputs, four-view alignment, the Door precision/recall tradeoff,
development-only selection and the final paired test with actual comparison images.

The selected inference method averages inverse-aligned Wall scores from four
orientations of the **same unchanged CNN** (`wall_alpha=1`) and adjusts the
original-view Door logit by **0.5**. Settings come from the same 20 validation
images; their exact already-measured development results are reused explicitly.
The third test contains 20 new official-test images, excluding all 83 previously
inspected identities. Every before/after pair uses identical image/SVG bytes,
768 input limit, checkpoint, class definitions and evaluation code.

| Final paired-test target | Original IoU | Improved IoU | Absolute change |
| --- | ---: | ---: | ---: |
| Wall | 0.688554 | 0.744911 | +5.6357 percentage points |
| Door | 0.519400 | 0.532424 | +1.3024 percentage points |

Wall precision/recall improved from 0.823732/0.807538 to 0.852739/0.854883.
Door recall improved from 0.616715 to 0.663696, while precision decreased from
0.766986 to 0.729135. Its 3.7851-point precision decrease passed the fixed
4-point budget; all other target/non-target conditions passed. Paired-image
bootstrap intervals for IoU change are Wall [0.036144, 0.072931] and Door
[0.003689, 0.020679], descriptive for this small fixed subset.

The candidate requires **four CNN forwards instead of one**. Warm full-prediction
calls on three preselected development inputs measured median **3.773433 s**
for baseline and **18.621441 s** for the candidate on the recorded Windows CPU
environment. This excludes loading, ground truth, polygon export and HTTP; it
is not a general application latency guarantee.

Two earlier rejected attempts remain visible in
[RecognitionComparison.html](RecognitionComparison.html) and
[RotationComparison.html](RotationComparison.html). They have different test
sets, so their scores must not be ranked as a same-data comparison. The latest
policy was adaptively planned after those failures; its new test was untouched
when selection was frozen. These pixel-region results do not establish accuracy
on every apartment drawing or correct physical wall/door topology.

- [Exact method, results and reproduction](docs/CONSERVATIVE_IMPROVEMENT.md)
- [Independent cached-development, split, metric and timing review](docs/CONSERVATIVE_PROTOCOL_REVIEW.md)
- [Frozen final paired measurements](docs/conservative_improvement/paired_test.json)

The current `RoomPlanner.html` includes refreshed real predictions for the three
original demo images. [RoomPlannerBaseline.html](RoomPlannerBaseline.html) and
`dist/data/floorplans_baseline.json` preserve the earlier application and geometry.
Post-inference polygon cleanup repaired **23 invalid regions to zero** across
rooms, walls, doors, windows and fixtures. It changed vector exports, keeping
the actual class-mask PNGs and all pixel evaluation results unchanged. Exact
before/after manifests, source hashes and the separate cleanup record are retained.
An independent polygon oracle checked 12 returned layouts and 167 continuous
0.5 m route corridors after cleanup, with no recorded violations. Actual-image
width 10 m is an assumed test calibration, not a measured room dimension.

Historical baseline demonstration: the first three original samples in the official 400-image
test split, compared against their original SVG annotations. Measured room
mIoU **0.643775**, icon mIoU **0.604836**, door IoU **0.625563**. This small
subset is not a complete benchmark or a furniture-layout quality measurement.
The checkpoint and architecture are unchanged; a documented NumPy 2 scalar
compatibility adjustment affects only the annotation parser.

The expanded December 6 evaluation uses 20 fixed official validation images
to compare 768 and 1024 input limits, then 20 separate official test images
with a setting frozen from development only. It excludes the original three
test examples. Selection, actual file hashes, per-image/per-class confusion
matrices, timing scopes and the unchanged checkpoint hash are recorded. The
predeclared rule retains **768**; a larger input improved some small-object
classes but reduced the combined non-background objective on development.
These are category-balanced convenience subsets, not the full benchmark or
verified performance on Korean apartment plans. See the
[evaluation method and actual results](docs/MODEL_EVALUATION.md).

The separate 20-image holdout at the frozen 768 setting measured room mIoU
**0.612536**, icon mIoU **0.588418**, door IoU **0.523384** and window IoU
**0.709466**. These are pixel-region metrics, not door-instance detection rates.
Recorded median network-plus-semantic-decoding time was **5.7045 s** on the
documented CPU environment; it excludes model loading, SVG parsing and exports.

Historical baseline Shapely verification covers 12 returned layouts and 125 continuous
0.5 m route corridors: no recorded furniture/corridor violations. The test
calibration of actual plans assumes image width 10 m solely for validation;
it is not a real physical measurement. No accessibility certificate, global
optimum or furnished-scene ground truth is claimed.

- [Model input/output and inference analysis](docs/MODEL_ANALYSIS.md)
- [Step-by-step model walkthrough](docs/MODEL_WALKTHROUGH.md)
- [Expanded evaluation protocol and reproduction](docs/MODEL_EVALUATION.md)
- [Independent split/metric review](docs/EVALUATION_PROTOCOL_REVIEW.md)
- [December 6 model-evaluation validation](docs/MODEL_EVALUATION_VALIDATION_2026_12_06.md)
- [Model and data provenance](floorplan_backend/README.md)
- [Raw model evaluation](dist/data/floorplan_evaluation.json)
- [Independent layout checks](docs/LAYOUT_VALIDATION.md)
- [Current delivery validation](docs/DELIVERY_VALIDATION.md)
- [Development stages and learning pipeline](docs/DEVELOPMENT_PIPELINE.md)
- [Licenses and attribution](THIRD_PARTY_NOTICES.md)

## Optional new-image model inference

Static HTML provides actual precomputed sample predictions, manual geometry
and live browser furniture optimization. **New-image neural segmentation
requires the optional Python service.** No public Python host is provisioned.

```bash
git clone https://github.com/wodoa44-dot/TermProj_infgi.git
cd TermProj_infgi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python dev_server.py
```

Windows: use `python -m venv .venv`, activate `.venv\Scripts\Activate.ps1`
and install `requirements-windows.txt` (Python 3.14 validated). Open
<http://127.0.0.1:3000>. Model downloads are explicit developer setup; inference
never downloads missing weights silently. Checkpoint URL/hash and original
data acquisition are documented in `floorplan_backend/README.md`.
This setup verifies/downloads both official checkpoints; it keeps the shipped
demo images, geometry and historical evaluations intact. The legacy
`scripts/prepare_all.py` regenerates the original baseline demonstrations and is
not needed to run the application.

When HTML and the service use different hosts, configure exact allowed origins
in `FIELDWORK_ALLOWED_ORIGINS` and enter the service address in the app.

The recognition service accepts only a frozen profile whose paired-test gates,
data/policy/selection links and inference sources still validate. Missing,
rejected or changed evidence falls back to the original decoder. Set
`FIELDWORK_RECOGNITION_MODE=baseline` in the process environment to select the
original decoder explicitly. The original `floorplan_backend.inference` Python
entry point remains the historical baseline. This recognition change adds no
new Python or browser packages.

## Reproduce and package

```bash
python -m pytest -q
node tests/test_geometry.cjs
node tests/test_optimizer.cjs
node tests/test_layout_restore.cjs
node tests/test_furniture_locks.cjs
node tests/test_navigation_quality.cjs
node tests/test_arrangement_diversity.cjs
node tests/test_planner_metrics.cjs
node tests/test_furniture_access.cjs
node tests/test_operation_space.cjs
node tests/test_door_identifiers.cjs
node scripts/validate_layouts.cjs
python tests/test_layout_shapely.py
node scripts/validate_locked_layouts.cjs
python tests/test_locked_layout_shapely.py
python scripts/build_standalone.py
```

No Node packages are needed for these browser tests. Model API tests use actual
prepared checkpoints; missing assets cause explicit skips. Geometry fixtures
are labeled synthetic. Browser/layout checks and model accuracy are separate.

To inspect the actual neural pipeline without replacing the published record:

```bash
python -m floorplan_backend.inspect_model --output .cache/model_inspection_rerun.json
```

Expanded evaluation acquisition, development comparison, selection and holdout
commands are in [MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md). Developers acquire
the original PNG/SVG files explicitly; HTML users do not install those assets.

Optional Docker configuration:

```bash
docker compose up html
docker compose --profile inference up --build inference
```

HTML is served on port 8080; inference on 3000. The inference build explicitly
downloads both official checkpoints. Docker was unavailable on
the validation machine, so its configuration is supplied but not build-tested.

## Attribution and course submission

CubiCasa dataset: CC BY-NC-SA 4.0. Source/model repository: CC BY-NC 4.0.
The included floorplan adaptations retain noncommercial/share-alike conditions.
Polygon clipping and bundled dependency notices are included in Git and the
single-file HTML. Keep meaningful Git commits and record actual team work.
Code, comments and UI are English. The team must prepare its own course slides;
no presentation deck is generated here.

## Build the trained interactive HTML

The selected learned fusion/native-head offsets are in assets/gate_pilot.
The generated RoomPlannerLearned.html is an interactive planner, separate from
RoomPlannerTraining.html's fixed experiment comparison. Both standalone planner
files contain all sample images, geometry and browser code; they do not run
the neural model in JavaScript.

```bash
bash scripts/run_gate_workspace.sh scripts/build_learned_samples.py
bash scripts/run_gate_workspace.sh scripts/build_standalone.py --profile final
bash scripts/run_gate_workspace.sh scripts/build_standalone.py --profile learned
```

The first command explicitly runs the prepared official base models and selected
learned offsets on the three source images. It requires the optional Python/GPU
environment; opening the generated HTML requires no package/model download.
New-image inference can use /api/floorplan/analyze?model_profile=learned_joint;
set ROOM_PLANNER_DEVICE=cuda on the prepared service when appropriate. The
reference profile remains final. The UI names the currently active model.

The original-resolution demo regression is recorded in
docs/learned_web_release.json. On those three reused scans, Wall IoU changed
from 0.8088/0.7087/0.8025 to 0.7456/0.6402/0.7201. This differs from the SKv4
20-image evaluation in resolution and target representation. No checkpoint
was reselected using these demo results; no general accuracy gain is claimed.

Developer UI checks use jsdom; it is not a browser runtime dependency:

```bash
npm ci --ignore-scripts
npm test
bash scripts/run_gate_workspace.sh -m pytest tests/test_learned_web.py -q
bash scripts/run_gate_workspace.sh scripts/check_final_web_layouts.py \
  --manifest dist/data/learned_samples.json \
  --output docs/learned_layout_validation.json --prefix learned
```

The independent arrangement check uses an explicitly assumed 10 m image width
solely as a test fixture. The app never assigns that scale or infers hinges.
All nine returned alternatives passed that check; this validates layout
integration against supplied geometry, not architectural detection accuracy.
