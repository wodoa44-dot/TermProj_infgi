# Room Planner-only delivery validation, December 4, 2026

December 7 structural experiment: [actual two-model line/junction recognition,
negative results and preserved-geometry release policy](STRUCTURE_RECOGNITION.md).

Latest December 6 increment: [floorplan-aware operation-space method and
validation](OPERATION_SPACE_IMPROVEMENT.md). It adds reviewed Door swings,
directional fronts, architectural proposals, an independent three-arm
comparison and desktop settings scrolling. Earlier measurements below remain
the historical delivery record.

The retained CubiCasa evaluation uses three original test SVGs. Model source,
checkpoint hash, aggregate confusion matrices and original/predicted images
remain available. The model measurements are from December 1, 2026, not
presented as a new December 4 benchmark. The Room Planner-only refactoring
preserved those results. The subsequent increment below adds fixed-furniture
constraints and UI validation without changing the model checkpoint.

Independent GEOS/Shapely checks 12 layouts and 125 continuous walking
corridors, including complete rotated footprints, holes, fixtures and
pairwise overlap. Actual-plan test scale assumes image width 10 m solely for
validation. See LAYOUT_VALIDATION.md and the raw oracle JSON.

Current verification commands:

```text
python -m pytest -q
node tests/test_geometry.cjs
node tests/test_optimizer.cjs
node tests/test_layout_restore.cjs
python scripts/build_standalone.py
```

API tests include actual CubiCasa upload inference when official assets exist;
otherwise they skip explicitly. Invalid uploads, missing assets, application
scope and static assets are checked without inventing predictions. Browser
and export regressions remain separate from model accuracy claims.

The standalone artifact includes local browser dependencies and actual sample
images. New neural inference still requires Python. Docker remains supplied
but execution-unverified because no Docker executable was available.
No course slide deck is generated. All current project prose/UI/code is English.

December 4 verification: 11 Python checks passed, including actual CubiCasa
upload inference and the independent layout oracle. JavaScript geometry,
19 optimizer checks and optimization-save/restore regression passed.

The standalone Room Planner page was opened in the browser on December 4.
Three arrangements were generated from a measured 5 x 4 m room; saving,
clearing and restoring retained all three items and alternative scores.
The 3D view was enabled and the planner-only layout was visually checked.

## Visible constraints and locked furniture increment

Furniture may now retain its exact position and rotation during arrangement.
The optimizer validates fixed furniture before searching, uses it as an initial
obstacle, infers a containing-room ID when the user selected any room, and
rejects nonfinite poses. Invalid fixed geometry or blocked circulation returns
no arrangement and corrective guidance. All-locked valid requests return one
unchanged arrangement. Diversity is measured among movable items.

The UI blocks locked dragging, nudging and rotation. Save/load and JSON records
retain locks. An older alternative cannot move, resize or remove a currently
locked item. Editing plan geometry, scale, furniture or requirements makes
previous results stale. Copies are initially unlocked. Windows and fixtures
now have visible overlays and legend entries; their SVG styling is inline so
the exported SVG preserves those overlays.

Actual checks performed on December 4:

- Full local Python suite: **17 passed, no skips**, including the actual
  official-checkpoint upload test. Thirteen are application/API/geometry checks;
  four are existing local contribution-helper checks. One existing Starlette
  TestClient deprecation warning was emitted.
- JavaScript optimizer: **39 scenarios passed**, including 20 fixed-furniture
  scenarios. Existing geometry and optimization-record restore checks passed.
- UI handler regression: **12 workflows passed**, covering pointer/keyboard
  locks, unlock, stale results, portable styling, save/import and failure states.
- Independent locked-layout oracle: **10 returned layouts, 42 continuous route
  corridors, zero footprint/corridor violations** across four synthetic exact-scale
  scenarios. Six invalid fixed-furniture cases returned no layouts. See
  [inputs and outputs](locked_layout_validation.json),
  [GEOS results](locked_layout_oracle.json) and
  [the independent test](../tests/test_locked_layout_shapely.py). These fixtures
  do not measure segmentation or learned furniture-layout quality.
- Browser verification used the rebuilt standalone HTML on localhost. In a
  measured 5 x 4 m room, two items generated three alternatives. A locked desk
  retained `translate(426 62) rotate(0)` after regeneration and arrow/R keys.
  Clear/load restored the lock and all three arrangements. The rotate control
  was disabled, and locking invalidated previous arrangements. The actual
  CubiCasa sample displayed window and fixed-fixture overlays.

The rebuilt standalone includes nine embedded sample images/masks, five inline
scripts and no external script/style dependency. Exact bytes/hash are in
[the build record](standalone_build.json). The model accuracy measurements are
unchanged. New-image neural inference still requires the optional Python service.

For the stage-by-stage goals, evidence and course rubric mapping, see
[the development pipeline](DEVELOPMENT_PIPELINE.md). Full polygon editing,
general undo/redo and project-state HTML export remain future work.

## Topology repair and independent HAWP-only increment

The latest structural increment retains 300 development, 140 regression and
200 matched-attribution rows, plus the 100-row development failure diagnosis.
It improves common junction F1 but misses the unchanged centerline promotion
gate, so the established planner polygons remain active. See
[method and measurements](TOPOLOGY_IMPROVEMENT.md) and the self-contained
[before/after viewer](../TopologyComparison.html).

The full Python suite completed with **223 passed, 1 skipped** and one existing
Starlette/httpx warning. Real independent HAWP-only inference and real version-2
two-model upload inference ran; missing-asset API mocks are explicitly labeled.
All ten JavaScript geometry/navigation/restore/operation suites passed.
Final artifacts have nine, one and one inline scripts respectively in the
planner, topology comparison and framework; each has zero external runtime
script/style files. Browser checks observed actual HAWP and fusion overlays,
SVG truth, edit controls, disabled candidate application, independent sidebar
scrolling and three manual-room layouts with a 0.60 m walking requirement.
Missing Wall/Door geometry in that manual room stays explicitly unavailable.
Artifact hashes and exact observations are in
[the new validation record](structure_v2/validation.json). Historical validation
counts above describe their own earlier increments.

## Short-wall graph refinement

The next increment preserves per-image junction F1 on all twenty reused-test
plans and slightly improves mean centerline F1 (0.960685 -> 0.960754). It restores
167 previously deleted true Wall pixels and 74 false pixels; true deletion falls
983 -> 816. The gain is small, the paired interval spans zero, and the original
deployment gates remain unmet. Both failed development approaches and every
candidate/control remain recorded.

The full Python suite passes **239 checks with 1 skip**, including actual
version-3 two-model API inference and exact baseline Wall/Door retention.
All ten JavaScript geometry/navigation/restore/operation suites pass. The
planner and new comparison are self-contained with zero external runtime files.
Browser inspection covers real recovery/failure cases, candidate fragment
boxes, disabled application, independent sidebar scrolling and three manual-room
layouts; that room explicitly lacks evaluated Wall/Door geometry.
See [method and reproduction](CENTERLINE_IMPROVEMENT.md),
[the independent viewer](../FragmentComparison.html) and
[the validation record](centerline_improvement/validation.json).
