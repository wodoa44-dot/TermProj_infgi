# Repair the two independently unserved furniture arrangements

This is a downstream furniture-search repair. CubiCasa source, pretrained
weights, masks, reviewed polygons and earlier recognition measurements are
unchanged. No new neural model or training is introduced. The standalone
[FurnitureAccessComparison.html](../FurnitureAccessComparison.html) contains
actual poses and independently recovered item paths, with no external runtime
files. The team prepares its own course presentation; no slides are generated.

## 1. Preserve and diagnose the failures

The previous release is `0e77188`. Its optimizer is preserved byte-for-byte as
`dist/optimizer-before-access.js`, SHA256
`dba8d5c57f77fa1f9fe8e4732098a9e5e0b5afc91140f5dcdb1684d0dbd1c1fd`.
`RoomPlannerBeforeAccess.html` preserves the prior standalone application.
Earlier arrangement experiments remain bound to that archived candidate source.
Their measured JSON and published HTML are not overwritten.

On the known `actual-03` task, the previous seed 2039 alternative 2 served four
of five requests; seed 2041 alternative 3 served two of five. Both kept valid
footprints, valid displayed swept corridors and all fixed Door routes. The
0.16 m proposal graph accepted them, while the independent 0.10 m graph could
not reach eligible service squares near all furniture. Grid sampling and nearby
service tolerances differed; this disagreement is not evidence that the previous
displayed line physically crossed a wall.

In the first failure, the closest independently reached square inside the
unserved desk's room was about 1.070 m from its footprint. In the second failure,
the corresponding distances for unserved sofa, table and chair were about
1.895, 1.213 and 0.835 m. The unchanged external service limit is about 0.454 m
at 0.50 m walking width. These exact diagnostics can be inspected in the report.

## 2. Add a complete-candidate access gate

The revised optimizer retains collision checks and all previous proposal graph
conditions. Candidate positions, seeded ordering, 24-restart benchmark limit,
20-trial/item limit and four-feasible-candidate shortlist are unchanged.

After a complete candidate passes the proposal checks, the app validates it on
a separate static graph targeting 0.10 m spacing. Both graphs are reused. A node
requires its entire walking square inside the reviewed room/Door union and clear
of walls/fixtures; an edge checks the whole swept square. Furniture then removes
intersecting nodes and edges. Marked door-clearance polygons remain forbidden
for furniture. Fixed poses cannot move or disappear.

Every placed item needs reachable service squares fully inside its assigned
room. On the final graph, the maximum nearby distance is the walking-square
half-diagonal plus one grid step: `0.25 * sqrt(2) + 0.10` m for this experiment.
The service model accepts any reachable side. A candidate failing access to
one item is excluded before scoring/diversity selection. The optimizer then
selects other complete candidates from the same bounded search; it does not
drop a request, shrink a footprint or reduce walking width to repair a failure.

Returned scores and routes use the final graph. Public validation of manual
edits and applying a restored alternative also uses the current final graph.
Older saved scores without final certification are labeled as such. The app
caps the final graph to 160 cells per image axis and reports actual spacing;
very large plans can therefore use spacing above 0.10 m. The controlled cases
all use the stated 0.10 m final spacing.

This is finite-grid geometry, not continuous-path completeness, front-facing
service orientation, ergonomic ground truth or an accessibility certificate.
Door-free components can have explicitly labeled room-access fallback
references; those are not physical entrances. Users must correct scale,
unrecognized obstacles and full door-swing clearance.

## 3. Freeze conditions and repeat the same comparison

[protocol.json](furniture_access_improvement/protocol.json) preserved the old
source, input cases, oracle hash and success criteria before implementation.
[selection.json](furniture_access_improvement/selection.json) froze the revised
source and measurement tools after the targeted nine-output development check,
before the complete repeated comparison. All these tasks were previously
inspected; this is targeted repair and regression, not a fresh holdout or
generalization study. Original partition names remain only provenance labels.

The selected optimizer SHA256 is
`ceb568c616c16ae95f027a970b829ff531ae62544d3414e6126e8ec08884f104`.
The exact old 18-case file is reused: three existing model-plan tasks and
fifteen synthetic tasks, seeds 2039/2040/2041. Each pair shares geometry, scale,
original furniture IDs/types/dimensions, room assignment, rotations, preferences,
locks, requirements and search limits. Actual-image width 10 m is an assumed
paired-test calibration, not surveyed room dimensions.

Both arms run unmodified original modules in fresh sequential workers, with
alternating order. Timed duration covers only `optimize` after module load and
input clone; worker startup/transfer and the independent oracle are excluded.
The 15-second wall cap includes worker startup. Native work counters disclose
the additional cost. The previous method's complete output equals the previous
published result for every one of the 54 case/seed rows, apart from the newly
measured timing envelope outside the result.

## 4. Assess every alternative with the unchanged oracle

The independent evaluator imports the unchanged
[arrangement_oracle.py](../scripts/arrangement_oracle.py), SHA256
`92f411ffa2cb4d755643e194dcc4d7df6f322ff76344e91127b203293b2c5920`.
It uses GEOS geometry and the same frozen 0.10 m reference graph, original Door
IDs and original request denominators. No acceptance threshold or reference
cell is changed. Every returned alternative is assessed, not only the best or
first output. The added per-item exporter uses those same reached-node sets
to recover full service paths and validates that its served IDs equal the
unchanged oracle verdict.

| Actual repeated outcome | Previous | Revised |
| --- | ---: | ---: |
| Target requests independently served across nine alternatives | 41/45 | 45/45 |
| Independently feasible target alternatives | 7/9 | 9/9 |
| Certified target counts for seeds 2039 / 2040 / 2041 | 2 / 3 / 2 | 3 / 3 / 3 |
| Independently feasible alternatives across all tasks | 160/162 | 162/162 |
| Independently served / returned furniture | 923/927 | 927/927 |
| Original request instances across alternatives | 936 | 936 |
| Best usable completion, mean across case/seeds | 98.6111% | 98.6111% |
| First-returned usable completion | 98.6111% | 98.6111% |
| Mean independently feasible distinct alternatives | 2.962963 | 3.000000 |
| Geometry / displayed-route errors | 0/0 | 0/0 |
| Unreached fixed Door tasks across all alternatives | 0 | 0 |
| Mean minimum Door-approach coverage across alternatives | 99.9794% | 99.9794% |
| Median isolated optimizer time | 1747.556 ms | 2121.188 ms |
| Maximum isolated optimizer time | 8154.654 ms | 9805.710 ms |
| Timeouts / execution errors | 0/0 | 0/0 |

All nine recorded conditions pass. No case/seed loses its best nominal or
independently usable count. The two target alternatives are replaced by
different poses under the same requests; their old invalid poses are not
relabeled as successful. Nine oversized-request instances remain unplaced,
so full original-request completion is not claimed. The first recommendation
already passed access in the preceding release; this repair improves the
other returned alternatives rather than claiming a first-output improvement.

Mean dynamic trials are identical at 593.629630 per call. Mean navigation calls
increase from 617.685185 to 641.740741 and BFS expansions from 772047.018519 to
848554.629630. Grid builds increase from one to two. Median time increases
about 21.4%; equal search budgets are not equal compute. Recorded times describe
this machine and workload, not a full browser latency guarantee.

## 5. Reproduce and inspect

Browser users open the current app or report directly, with no installation,
model download, ChatGPT account or API key. New-image neural inference retains
the existing optional Python setup; sample neural predictions are precomputed
and furniture optimization runs live in JavaScript.

This document describes the release at commit `1818742`. The current app adds
reviewed operation spaces and architectural proposals. For this historical
experiment's exact runner/source bindings, check out `1818742` in a separate
worktree before using the commands below. The current report builder can still
package the archived access-repair sources without rerunning that experiment.

Developers use the existing repository Python requirements and Node. No new
dependency or checkpoint is required for this repair. Choose a fresh result
directory; measurement and evaluation tools refuse to overwrite frozen results:

```text
node scripts/compare_furniture_access.cjs --output-dir docs/furniture_access_improvement/reproduction
python scripts/evaluate_furniture_access.py --results-dir docs/furniture_access_improvement/reproduction
python scripts/build_furniture_access_comparison.py --results-dir docs/furniture_access_improvement/reproduction --output FurnitureAccessReproduction.html
python scripts/build_standalone.py
```

Repeat testing of published inputs is reproduction, not a new unseen test.
The report builder verifies source/input/selection/result hashes before
packaging. It does not run a model or invent new arrangements.

```text
node tests/test_furniture_access.cjs
node tests/test_navigation_quality.cjs
node tests/test_optimizer.cjs
node tests/test_planner_metrics.cjs
python -m pytest -q --ignore=tests/test_commit_roles.py
```

Completed validation: Python **189 passed, 1 skipped, 1 existing deprecation
warning in 53.39 s**; all eight relevant JavaScript suites passed, including
three targeted access scenarios and ten metric/width/legacy UI workflows.
Five new Python tests independently audit bindings, exact old outputs,
denominators, complete aggregates, exported item paths and all nine target
alternatives by rerunning the unchanged GEOS assessment. Current lock evidence
was regenerated only after archiving its previous version.

The standalone app SHA256 is
`856259df3f1a45f7b992212e49e108d278b1b489132b33c6d570331c9f4491dc`.
The standalone comparison SHA256 is
`83d5499e6a937a64977d4bb6de04d2b2a830a1df1c78ead34938ecd4aefd84be`.
Actual measured evidence is in
[regression/summary.json](furniture_access_improvement/regression/summary.json),
[regression/oracle.json](furniture_access_improvement/regression/oracle.json)
and [regression/comparison.json](furniture_access_improvement/regression/comparison.json).

Local browser checks verified both exception buttons, per-item route selection,
the 4/5 to 5/5 and 2/5 to 5/5 changes, aggregate results and narrow-screen
diagrams. The actual app also generated three layouts in a measured 5 by 4 m
room with bed and desk, retained the supported 0.60 m requirement, and displayed
final access passed on the 0.10 m grid. Missing wall/Door geometry was explicitly
unevaluated. No saved user layout was overwritten.

## Public delivery

Release `612cd43a09677623b753f497dd490e4870c5db6e` was pushed to the approved
repository. GitHub Pages [build 47649017733](https://github.com/wodoa44-dot/TermProj_infgi/actions/runs/47649017733)
completed successfully. Direct public HTTP checks for the app, comparison,
before snapshot, both optimizer versions and final summary returned 200 and
matched the local bytes exactly. The public comparison overlay and a fresh
public app generation with 0.60 m width and final 0.10 m access passed were
verified in the browser. The simple smoke call measured 0.35 s, separately from
benchmark timing. See [exact public checks](furniture_access_improvement/public_delivery.json).
