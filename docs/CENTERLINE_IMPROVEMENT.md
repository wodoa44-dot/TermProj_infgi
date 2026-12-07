# Short-wall recovery with unchanged junction performance

Open the self-contained [before/after comparison](https://wodoa44-dot.github.io/TermProj_infgi/FragmentComparison.html)
or [Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html).

**On the same twenty regression plans, junction F1 is unchanged on every image,
and mean centerline F1 increases slightly from 0.960685 to 0.960754.** True Wall
pixels deleted by the previous decoder decrease from 983 to 816 (17.0%). The
effect is small, one image loses centerline F1, and the descriptive confidence
interval includes zero. This is not a large or unseen-data accuracy gain.
The original stronger-baseline deployment gates remain unmet; established
planner geometry stays active and the new candidate is inspectable.

## 1. Diagnose deletion before changing the filter

The two pretrained models, input transformations, weights and official SVG
scorer are unchanged. Their exact source/checkpoint identities remain in
[model provenance](structure_improvement/models.json). Model output is actual
source/image-bound cached CubiCasa and HAWP inference, not synthetic prediction.
The same 20 development and 20 previously used test PNG/SVG identities remain
in the new [manifest](centerline_improvement/manifest.json).

The previous decoder removes unsupported components of at most 16 work pixels.
Development diagnosis finds 96 removed components with centerline pixels near
the truth skeleton and 69 without such near-truth pixels. Both groups have
median area three pixels and median nearby-ink support 1.0. Size/darkness alone
therefore cannot distinguish a genuine short wall from drawing clutter.
Near-truth coverage is the unchanged tolerance measure, not proof that every
predicted pixel is a semantic Wall. Actual pixel truth is counted separately.
The [full short-fragment diagnosis](fragment_improvement/diagnosis.json) retains
coordinates, stroke geometry, raw model evidence and true/false pixel deletion.

## 2. Preserve negative development experiments

A first 12-profile trial retains fragments using proximity, elongation, drawing
ink and raw HAWP/typed-head agreement. It restores 1,247 true Wall pixels on
development, but also introduces detached terminals. Its best-centerline choice
has centerline F1 0.959428 and junction F1 0.420970, versus the previous ensemble's
0.959074 / 0.427443. It fails the joint development target and is not used as the
new method. All 300 trial rows and its frozen choice remain in
[fragment_improvement](fragment_improvement/development.json). A separate control
later measures this already chosen precursor during the final comparison;
it is never reselected using test results.

A second development-only diagnostic considers unsupported compact components
above the old area cutoff. Its proposed rule removes 355 true versus 242 false
Wall pixels. That deletion is rejected. No larger-island removal enters the
final decoder. The [negative diagnostic](centerline_improvement/diagnosis.json)
and its source are retained rather than hidden.

## 3. Use predicted line topology to decide restoration

The final change is an explicit decoder after the unchanged pretrained models,
not a trained classifier, new backbone or altered evaluation metric:

1. Reproduce the previous removal candidates and its supported line graph.
2. Review short strokes using original-image ink, elongation, nearby predicted
   walls and actual HAWP/typed-head evidence. Small area merely nominates review.
3. Propose a connected collinear join or narrow parallel-surface assimilation;
   test optional two-ended joins as a separate development factor. Preserve the
   entire original fragment. Require drawing support and avoid predicted
   openings or a third unsupported component. Nearby walls are predictions,
   not user-certified structures.
4. Read an independent thinning of a local predicted-mask window. The selected
   **separate budget** permits neither endpoint-cluster nor branch-cluster count
   to increase. Crop-edge terminals are excluded by a fixed margin. This uses
   no SVG, truth-point correspondence or evaluation F1.
5. A new enclosure additionally requires an observed HAWP line across both
   terminals. Bounded notch filling may add pixels locally, but cannot erase
   original fragment/wall pixels. Unknown or missed openings can still be wrong.
6. Keep the previous six-pixel gap rule, opening protection, contour widths and
   existing typed-junction wall pixels. Do not restore an isolated ambiguous
   piece merely to increase pixel count.

The graph guard is a structural regularizer, not a mathematical guarantee of
ground-truth junction F1. Rejected pieces can include true short walls. The
independent measurements below determine whether that trade-off helped.

## 4. Freeze development, then compare the same conditions

All 16 profiles combine retention rule {neural, combined}, nearby-wall distance
{3,9}, local graph budget {separate,total} and optional two-ended attachment.
The 400-row development report retains all controls and rejected profiles.
The selected profile is **combined / distance 9 / separate budget / two-ended
false**. It restores 502 true and 143 false previously removed Wall pixels on
development. Junction F1 stays exactly 0.427443; centerline F1 rises from
0.959074 to 0.959238. The broader 0.0005 effect-size target is not met.

The [selection](centerline_improvement/selection.json) binds all model/decoder/
scorer source hashes, PNG/SVG manifest, diagnostic, failed-precursor selection,
protocol and development result before the 20-image regression. No parameter
or source retuning follows that regression. These images appeared in earlier
studies, so this remains **adaptive reused-test convenience data, not unseen**.

| Same 20 regression plans | Wall IoU | Centerline F1 | Junction F1 |
| --- | ---: | ---: | ---: |
| Established semantic baseline | 0.744911 | 0.961998 | 0.508348 |
| Previous improved ensemble | 0.744995 | 0.960685 | 0.529011 |
| Keep every short component | 0.745054 | 0.961967 | 0.510330 |
| Development-selected evidence-only precursor | 0.745081 | 0.960941 | 0.521589 |
| **Graph-guarded restoration** | **0.745039** | **0.960754** | **0.529011** |
| Same final rule without its graph guard | 0.745014 | 0.960661 | 0.528242 |

The no-guard ablation has the same selected features and physical proposals,
with only the local node acceptance constraint disabled. This isolates the
guard rather than independently tuning another test configuration.

Wall IoU pools native-resolution class-2 intersections/unions. Centerline and
degree-change junction metrics use the same Wall/Railing work-grid masks,
skeletonizer, full denominators, one-to-one point matches and 0.5%/1%/2% diagonal
tolerances as before. The table averages per-image F1 at 1%. These are rendered
mask junctions, not calibrated accuracy of raw neural point heatmaps.

Compared with the previous improved ensemble:

- Centerline F1: four images improve, fifteen tie and one declines. Mean delta
  is +0.00006978; the 2,000-resample seed-2039 descriptive paired interval is
  [-0.00014742, +0.00032343]. It includes zero, so broad improvement is not
  established. The declining image is `conservativetest_03` and remains selectable.
- Junction F1: twenty images tie exactly; no per-image junction score decreases.
- Previously removed original Wall pixels: 167 true and 74 false pixels are
  restored. True deletions decrease 983 -> 816; false deletions decrease
  1,009 -> 935. Added connecting regions contribute another 86 true and
  36 false Wall pixels. No claim is made that every restoration is correct.
- Ten of 100 reviewed tiny components are retained/attached. Spurious/missed
  matched-node connection pairs remain 0 / 446. These pairs cover matched nodes,
  not all graph edges.
- Door/Window masks remain unchanged, new Wall pixels in predicted openings
  remain zero, and exported geometry is valid.

All 120 final rows and paired image deltas remain in
[regression.json](centerline_improvement/regression.json). A strict positive
centerline gain with nondecreasing junction F1 occurs on both partitions, but
the larger predeclared +0.0005 task target does not. Original deployment still
requires +0.005 centerline F1 relative to the stronger semantic baseline and
all opening/geometry checks. It fails; the source-bound
[decision](centerline_improvement/decision.json) has `promotedMethod: null`.
No threshold is silently lowered to activate rejected geometry.

## 5. Use the independent HTML and reproduce inference

Open `RoomPlanner.html` or `FragmentComparison.html` directly after updating
the repository. All required browser data, images and scripts are embedded.
No account, Python, API key or additional browser model download is needed.
Select **Short-wall graph protection**, then enable **Show candidate fragment
decisions**: green boxes mark retained candidate fragments; red boxes mark
pieces not restored. These inspection boxes do not change active obstacles.
The left settings pane retains independent scrolling on wide screens.

New-image inference uses the existing optional environment and two verified
weights, with no extra runtime package/model introduced by this increment:

```text
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python dev_server.py
```

At localhost:3000 enable **Include line models in uploaded-image analysis**.
The app sends `POST /api/floorplan/analyze?include_structure=true&structure_version=3`.
Default semantic inference and explicit versions 1/2 remain available. The
server executes both actual models, returns reviewed fragments and comparison
branches, and preserves baseline geometry when deployment gates fail. Uploads
are temporary and deleted; no physical scale is invented. GitHub Pages serves
static artifacts and is not a public Python inference host.

Restore exact licensed inputs and repeat the published frozen choice:

```text
python scripts/acquire_frozen_recognition.py --manifest docs/centerline_improvement/manifest.json
python -m floorplan_backend.evaluate_centerline --partition holdout --output docs/centerline_improvement/reproduction.json
```

The runner refuses existing outputs. To repeat development independently, use
a fresh directory; later holdout repetitions continue using the published root
selection, not that new development choice:

```text
python -m floorplan_backend.evaluate_centerline --partition development --output docs/centerline_improvement/reproduction/development.json
python scripts/build_fragment_artifacts.py
python scripts/build_fragment_comparison.py
python scripts/build_standalone.py
python -m pytest -q --ignore=tests/test_commit_roles.py
```

Actual image/source/array-bound neural caches are reused to isolate decoder
effects. This is not forty fresh forwards or an equal-compute timing benchmark.
Shared feature preparation and previous-result timing reuse are disclosed in
the raw rows. Real version-3 two-model upload inference is checked separately.
Source, model, comparison and artifact validation are recorded in
[validation.json](centerline_improvement/validation.json). No presentation
slides are generated.

Final validation: **239 Python checks passed, 1 skipped**, with one existing
Starlette/httpx warning in 87.09 s. Actual version-3 inference executes both
pretrained checkpoints and verifies exact baseline Wall/Door geometry retention.
All ten JavaScript geometry/navigation/restore/operation suites pass. Browser
checks observe the largest recovery case, the declining case, real fragment
boxes, disabled candidate application, independent left-pane scrolling and
three measured-room layouts with two front-use targets and a 0.60 m walkway.
Unavailable manual-room Wall/Door checks remain labeled rather than certified.

Public delivery also passed: eight canonical resources returned HTTP 200 and
matched local/committed bytes exactly. Public browser inspection confirms the
paired metrics, six rendered fragment boxes, final version-3 instructions and
disabled geometry application, with empty error logs. Exact release identities
and observations are in [public_delivery.json](centerline_improvement/public_delivery.json).
