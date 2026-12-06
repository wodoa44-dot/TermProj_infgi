# Floorplan-aware furniture placement and reviewed operation spaces

The current browser application uses the recognized drawing to propose furniture
poses, then rejects poses that prevent operation or circulation. The actual
[comparison](https://wodoa44-dot.github.io/TermProj_infgi/OperationSpaceComparison.html)
contains all recorded inputs and outputs. The
[framework](https://wodoa44-dot.github.io/TermProj_infgi/Framework.html) connects the
model to the application. Both are self-contained HTML files.

## 1. Represent the architectural problem

CubiCasa5K remains the single pretrained neural model. Its room, Wall, Door,
window and fixture masks become polygons in original-image coordinates. A known
length supplies pixels per meter. Users review the geometry, room names and
operation dimensions before physical layout claims are meaningful. No hinge,
physical entrance, furniture front or real-world scale is learned in this work.

The representation has three connected levels:

| Level | Drawing information | Role in the actual implementation |
| --- | --- | --- |
| Semantic | Room identity, label, polygon, holes and area | Assigned rooms restrict candidates; explicit priors prefer appropriate labels for unassigned furniture. |
| Topological | Full-width Door approach ports and room/component membership | The navigation terminals define required route tasks. `floorplan-method.analyze()` exposes their room-Door graph for inspection. A selected entrance roots routes when usable. |
| Metric | Boundary segments, inward normals, windows, solids and measured scale | Boundary/window anchors propose positions and angles; polygon and walking-square checks accept or reject them. |

The room-Door graph is a projection of the navigation terminals, not a learned
graph, an additional GNN or a separately optimized room assignment. Circulation
uses the underlying certified cells and ports. A missing physical entrance is
labeled as a geometric reference; no-Door room-access fallbacks are also labeled.

For a boundary segment with unit tangent `t`, inward normal `n` and start `a`,
an anchor center is `a + s*t + (halfNormalExtent + 0.04 m)*n`. The rotation maps
the configured local front direction onto `n`. Meaningful boundary segments are
at least 0.65 m long. Five positions along each usable segment and relevant
projected window centers add candidates. Uniform grid proposals remain a fallback.
These constants are declared design choices, not learned architectural rules.
Explicit fixed rotation and locked poses remain exact.

Room priors are soft candidate-ordering rules: for example, unassigned beds
prefer Bedroom and sofas prefer Living room. They do not override a user's room
assignment or guarantee that the highest-level room preference is satisfied.
Window preference uses geometric proximity, not daylight simulation or a measured
illumination model. Candidate provenance is retained in each returned item.

## 2. Separate operation geometry from ordinary footprints

A reviewed Door stores `swing.reviewed`, `hinge`, `closedTip`, `sweepDeg`,
`marginM` and `thicknessM`. Points use original-image pixels; dimensions use
meters. Positive rotation is clockwise on image coordinates. The interface
supports opening magnitudes of 5-180 degrees and validates a 0.2-3 m leaf length.
Unknown swings remain unknown, with existing Door-mask collision checks retained.

`dist/usage-geometry.js` constructs a **circumscribed**, rather than inscribed,
sweep approximation from circle tangents at intervals of at most two degrees.
An axis-aligned square Minkowski reserve of
`max(marginM, thicknessM / 2)` expands it conservatively. Furniture and requested
front-use rectangles cannot occupy that reserve. Reviewed invalid swing geometry
blocks optimization. The fully open leaf is a separate walking obstacle; the
whole temporary swing is not treated as permanently solid walking space.

Furniture `usage` records `enabled`, `frontSide`, `widthM` and `depthM`. The local
front edge rotates with the item. The entire front-use rectangle must remain
inside its assigned room, outside holes and clear of walls, Door masks, fixtures,
other furniture and reviewed swing reserves. Its shared boundary with its own
furniture body is allowed. Front-use rectangles may overlap as shared floor;
simultaneous use by multiple people is not established. Editable defaults are
design assumptions, not ergonomic or legal standards.

All existing exterior, hole, wall, Door-mask, fixed-fixture, furniture and lock
constraints remain. A footprint that fits is insufficient when its front cannot
be used. Older requests without configured fronts retain explicit any-side
access rather than silently receiving new assumptions.

## 3. Search, certify and explain alternatives

Seeded multi-start search proposes poses using architectural anchors plus the
grid fallback. Candidate ordering combines room suitability, explicit furniture
preferences, room-relative geometry and empty-plan route heat. Incremental
walking checks compare a bounded shortlist of feasible positions. This remains
an explicit heuristic search, not a trained furniture generator or a claim of
global optimality.

The proposal graph targets 0.16 m spacing. Each walking node represents a
**complete square** of the requested width; graph edges check swept rectangles.
Nodes and edges must clear furniture, fixtures, walls outside openings and the
fully opened reviewed leaf. Each configured front needs a reachable full square
inside that exact front rectangle and its assigned room. Access to a different
side does not substitute. Every complete candidate also passes the final target
0.10 m graph before ranking and diversity selection. Grids are bounded to 160
cells per axis, so large plans report a larger actual step. A finite graph can
miss a continuous path; it is not a continuous accessibility proof.

Only candidates with the best returned item count enter alternative selection.
The displayed score is a normalized weighted heuristic:

| Objective | Request completion | Circulation | Available preferences | Room-relative balance |
| --- | ---: | ---: | ---: | ---: |
| Space | 0.55 | 0.25 | 0.15 | 0.05 |
| Circulation | 0.40 | 0.45 | 0.10 | 0.05 |
| Balance | 0.40 | 0.25 | 0.15 | 0.20 |

Unavailable preference components are omitted and remaining weights normalized.
Internal score increases are not reported as independent accuracy. Identical
copies are matched by minimum assignment before testing distinctness; swapping
IDs does not create another alternative. A configured front makes 180-degree
rotation functionally distinct. Fewer than three outputs and unplaced original
requests remain visible. An exhausted search does not prove infeasibility.

## 4. Compare three methods on identical physical inputs

The frozen [protocol](operation_space_improvement/protocol.json), declared
[methodology revision](operation_space_improvement/methodology_revision.json) and
[selection](operation_space_improvement/selection.json) precede the recorded run.
The previous complete app is `RoomPlannerBeforeOperation.html`, from `1818742`.
The archived source is `dist/optimizer-before-operation.js`.

| Method | Operation constraints | Proposal method |
| --- | --- | --- |
| `before` | Previous any-side method, subsequently assessed against the new requested operations | Archived grid search |
| `usage_grid` | Reviewed swings, open leaf, front-use zones and final front access | Uniform grid, including four front-sensitive cardinal orientations |
| `architectural` | Same revised operation constraints | Architectural anchors, room priors and grid fallback |

Fifteen tasks use seeds 2039/2040/2041: 45 case-seed groups and **135 optimizer
calls**. Physical input hashes match across all arms: geometry, scale, original
requests, dimensions, room assignments, locks, reviewed swings and front zones.
Upper limits remain 24 restarts, 20 dynamic trials/item, a four-feasible-position
shortlist and 0.50 m walking width. The live interface uses 18 restarts.
Candidate spaces differ, including meaningful reversed-front and wall-relative
angles; equal upper limits do not imply equal proposals or compute.

Twelve tasks have controlled synthetic geometry: hinged/mirrored/opposing
entries, fixed island, room hole, window study, narrow room, angled bedroom,
semantic two-room plan, reviewed lock, impossible front and invalid locked front.
The last two deliberately require refusal. Three tasks reuse existing real CNN
predictions with an **assumed image width of 10 m**, not measured physical scale.
Those three have configured fronts but **unreviewed hinges**. Four controlled
cases were inspected during development. This is known-case repair/ablation
evidence; it is not an unseen model benchmark or a newly held-out study.

The independent Python oracle imports the unchanged legacy GEOS evaluator.
Added operation checks use analytic circular sectors: wedge clipping and exact
distance to the circle, with an independent margin construction. They do not
reuse the JavaScript sweep polygon as their acceptance geometry. An independent
0.10 m full-width graph includes the opened leaf and checks each requested
front plus fixed Door tasks. Every returned alternative and every original
request is assessed, including omissions. Geometry errors and failed routes
are retained rather than discarded as unsuccessful trials.

## 5. Actual measurements and attribution

Full source-bound results: [comparison](operation_space_improvement/comparison_v1/comparison.json),
[independent assessments](operation_space_improvement/comparison_v1/oracle.json)
and [aggregate](operation_space_improvement/comparison_v1/summary.json).

| Recorded measurement | Before | Operations + grid | Operations + architecture |
| --- | ---: | ---: | ---: |
| Returned alternatives | 129 | 117 | 117 |
| Independently operational alternatives | 2 | 117 | 117 |
| Best returned / original items across runs | 153/153 | 147/153 | 147/153 |
| Independently usable best items | 6 | 147 | 147 |
| Mean best operational request completion over all case-seeds | 4.44% | 86.67% | 86.67% |
| Correct refusals, invalid/impossible case-seed runs | 0/6 | 6/6 | 6/6 |
| Legacy footprint error records | 0 | 0 | 0 |
| Swing / front error records | 8/374 | 0/0 | 0/0 |
| Open-leaf geometry / displayed-route error records | 4/101 | 0/0 | 0/0 |
| Unreached placed fronts / fixed Door tasks | 201/0 | 0/0 | 0/0 |
| Mean boundary alignment error, all returned layouts | 1.7175 degrees | 1.8763 degrees | 0.2838 degrees |
| Mean boundary alignment error, angled-bedroom layouts | 23.0000 degrees | 23.0000 degrees | 2.5556 degrees |
| Mean window gap, requested near-window items | 0.03389 m | 0.05150 m | 0.00889 m |
| Room-function preference matches / eligible returned items | 1/18 | 4/18 | 12/18 |
| Median optimizer duration | 804.948 ms | 1275.926 ms | 1607.183 ms |
| Maximum optimizer duration | 4461.439 ms | 9246.505 ms | 9316.420 ms |
| Execution errors / timeouts | 0/0 | 0/0 | 0/0 |

Every nonblocked revised case-seed produces three independently usable distinct
alternatives: 39 x 3 = 117 per revised arm. All 147 requests in those nonblocked
runs are placed and served. The other six request instances are deliberately
invalid/impossible and correctly refused; full completion of all 153 requests
is not claimed. These are repeated request instances, not 147 distinct physical
furniture examples. Error-record counts may include several records per item
or layout and are not counts of unique failing layouts.

Operation constraints account for the validity improvement over the old method.
Architectural proposals improve the explicit wall/window/room objectives, but
**do not increase packing or functional completion over `usage_grid` here**.
Boundary alignment and room-prior adherence are geometric/design objectives,
not human preference ratings or CNN accuracy. No model weights, source masks
or original model-plan manifest were changed.

Timing uses fresh sequential workers with rotating method order. It measures
the optimizer after module loading, excluding startup/transfer and the Python
oracle. The wall cap is 15 s. These times describe this workload and computer,
not browser latency guarantees. All seven recorded acceptance gates pass.

## 6. Run, reproduce and inspect

Browser users open the public app or `RoomPlanner.html` directly after cloning.
Sample images, masks, geometry and eight JavaScript blocks are embedded. Sample
viewing and live furniture search need no additional download, Python, account
or API key. New-image neural segmentation retains its optional documented Python
and model setup; no public neural inference host is claimed.

Developers use the existing Python requirements and Node. No additional model,
browser package or Python dependency is introduced by this change. Run from the
repository root and choose an unused output directory:

```text
node scripts/compare_operation_space.cjs --output-dir docs/operation_space_improvement/reproduction
python scripts/evaluate_operation_space.py --results-dir docs/operation_space_improvement/reproduction
python scripts/build_operation_comparison.py --results-dir docs/operation_space_improvement/reproduction --output OperationReproduction.html
python scripts/build_standalone.py
```

The runner refuses to overwrite frozen results; evaluator and report builder
verify input/source/result bindings. The recorded final optimizer SHA256 is
`0267a128cf39d9ceedc20d7467c73a1c297140c9f4518bca0f49f0748ecb754c`.
The unchanged model-plan manifest SHA256 is
`28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0`.
All other exact sources and modules are listed in `selection.json`.

Relevant developer checks:

```text
node tests/test_operation_space.cjs
node tests/test_door_identifiers.cjs
node tests/test_layout_restore.cjs
node tests/test_planner_metrics.cjs
python -m pytest -q --ignore=tests/test_commit_roles.py
```

Completed validation: Python **195 passed, 1 skipped** in 34.37 s, with one
existing Starlette/httpx deprecation warning; nine geometry/navigation/restore
JavaScript suites passed. The subsequent UI-only Door-identifier fix passed
the additional real-sample/duplicate-ID test and repeated restore/metric suites.
It assigns selectable IDs to copied contours without editing model geometry.
The six new Python evidence tests audit exact bindings, all 135 paired inputs,
complete aggregates, analytic swing examples, independent reassessments and
copy-matched distinctness. The previous lock evidence was archived before the
current source-bound lock validation was regenerated.

Local browser verification observed independent left-pane scrolling at
1280 x 900 with the right plan fixed, and generated three alternatives in a
measured 5 x 4 m room with a reviewed swing, bed/desk fronts and a 0.60 m walkway.
The app reported two configured-front targets and a passed final 0.10 m graph.
All real-sample Door choices now have stable identifiers and are selectable.
The comparison's angled-room overlays, seed/task controls, explicit blocked-task
outputs and measured-results table were checked. The framework's graph/anchor
blocks expanded to their actual source explanations. No user-saved layout was
overwritten.

Public deployment `513ea21` completed successfully. Eight canonical public URLs
returned HTTP 200 with bytes exactly matching the local committed artifacts,
including all three HTML outputs, the frozen previous app, the three solver
modules and measured summary. The public app generated three 2/2-item layouts
with one reviewed swing and two fronts under a 0.60 m requirement. Projected
3D showed the operation regions, camera dragging visibly rotated the scene,
and left-pane scrolling retained the right scene and page position. No captured
console error was reported. This simple manual room has no explicit Wall masks,
which the UI labels as unevaluated; wall checks are covered by the separate
controlled fixtures. Exact public hashes and observed browser scope are recorded
in [public_delivery.json](operation_space_improvement/public_delivery.json).

Remaining limits include supplied geometry errors, finite candidate/grid search,
user-reviewed hinges, unvalidated comfort assumptions, shared use-space floor,
unknown furniture heights and no global optimality/accessibility proof.
No course presentation slides are generated.
