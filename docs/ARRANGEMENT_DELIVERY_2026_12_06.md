# Arrangement delivery checks — 2026-12-06

This delivery changes automatic furniture placement and its browser explanation.
The CubiCasa checkpoint, inference code, three retained model predictions and
earlier recognition evaluations remain unchanged. The team creates its own
course presentation; no slides were generated.

## Delivered behavior

1. Validate rotated footprints against supplied room boundaries/holes, walls,
   door-clearance regions, fixtures and other furniture. Preserve locked poses.
2. Preserve fixed empty-plan door-approach targets and compare full-width grid
   routes. A disconnected component cannot improve its score by disappearing
   from the walking-area denominator. Furniture without a usable room access
   region is rejected by the application graph.
3. Compare up to four feasible candidate poses within the existing trial cap.
   Rank request completion first, then explicit route/approach, room balance
   and requested placement preferences. Show actual paths, unavailable tasks,
   unplaced requests and legacy versus current scoring semantics.
4. Count physical alternatives after matching identical copies; copy IDs and
   square rotations alone do not produce distinct layouts.
5. Keep English-grammar walking-width requirements consistent in generation,
   application and displayed validation. Save/restore/export workflows remain.

## Actual paired evaluation

The frozen old optimizer is the published `f7f508c` version. The selected new
optimizer SHA256 is
`dba8d5c57f77fa1f9fe8e4732098a9e5e0b5afc91140f5dcdb1684d0dbd1c1fd`.
Source-bound development contains eight tasks with three seeds each; the final
task holdout contains ten tasks with three seeds each. A pair shares all input
geometry, calibration, original requests, locks, requirements, seed, 24 restarts
and 20 candidate trials per item. The revised search does more actual work.
The production UI uses 18 restarts; benchmark timing is not UI latency.

The common GEOS evaluator uses a separate 0.10 m graph and complete walking
squares/swept edges. Fixed Door IDs and original request denominators are kept.
Headline door metrics use a frozen best-of-returned representative; default
first-returned completion is measured separately.

| Final task-holdout measurement | Previous | Revised |
| --- | ---: | ---: |
| Mean minimum Door-approach coverage | 73.0776% | 100.0000% |
| Matched Door-pair mean detour ratio | 1.033493 | 1.001029 |
| First-returned independently usable request completion | 87.5% | 97.5% |
| Best independently usable request completion | 97.5% | 97.5% |
| Mean independently feasible distinct alternatives | 2.633333 | 2.933333 |
| Geometry / displayed-route errors across all 90 outputs | 0 / 0 | 0 / 0 |
| Isolated optimizer median | 819.966 ms | 1599.808 ms |
| Isolated optimizer maximum | 3373.949 ms | 6162.356 ms |

No fixed Door-pair loss or best completion-count regression was observed.
The original development 2% detour gate failed and stays failed. A separate
application policy was declared after development and frozen before final
holdout outputs. Final holdout passed both the original gate and that separate
policy. An initial incomplete profiling attempt and its timeout remain archived.

Limits: three tasks use existing real-image predictions; fifteen are synthetic.
Only one known real-image plan is in the final task holdout. Assumed image width
10 m is a test calibration, not a measured room dimension. On `actual-03`,
candidate seed 2039 alternative 2 serves 4/5 items and seed 2041 alternative 3
serves 2/5 under the independent graph, despite valid footprints and Door routes.
Those runs yield only two independently certified distinct alternatives. Both
are visible directly in the comparison page. App/common grid and finite access
tolerances differ. The oversized case retains an unplaced fourth request. No
global optimum, physical accessibility guarantee or furniture-scene ground truth
is claimed. Scale and geometry review are required for real use.

## Completed checks

- Python: `python -m pytest -q --ignore=tests/test_commit_roles.py` completed
  with **184 passed, 1 skipped, 1 warning in 97.17 s**. The warning is the
  existing Starlette/httpx test-client deprecation. The ignored commit-helper
  test is unrelated pre-existing local work, not part of this delivery.
- JavaScript: geometry 16 assertions, optimizer 39 scenarios, layout restore
  10 assertions, navigation quality 6 grouped scenarios, arrangement diversity
  6 cases, furniture locks 12 workflows, and placement-metric UI 9 workflows
  passed. No Node package installation was needed.
- Nine focused Python protocol/result tests independently recomputed the
  reported aggregates, original and adaptive decisions, request denominators,
  source bindings and development-before-holdout ordering.
- The old lock-validation records were archived before current-source regression
  records were generated. The two independent lock-validation Python tests pass.
- Final comparison Python syntax and embedded JavaScript syntax passed; all
  input/result/source hash checks passed. Existing recognition evidence passed
  its independent verifier and was not regenerated.
- Local browser: a measured 5 by 4 m room with a bed and desk produced three
  candidates; the supported `keep 0.6 m walkway` requirement overrode the 0.5 m
  control consistently. Missing wall/Door regions were reported as unevaluated.
  The actual comparison's paired overlays, result tables and direct controls
  for independent access exceptions were exercised in the browser.

## Browser packaging and reproduction

`RoomPlanner.html` is 2,327,256 bytes, SHA256
`7a726fa64bdefe49deca090592fd4148472b1f311014cec7d75564a9d67ebc12`.
It contains nine sample-photo/mask assets and five inline scripts. The
standalone comparison is 9,602,229 bytes, SHA256
`b2651b10f60612f22ba3fe3af484252d84bb33a1a1bba277d4a235ba9d2ff7ce`.
Both require no additional browser asset/package download, account or API key.
Sample neural predictions are precomputed; furniture optimization is live
browser computation. New-image neural inference still uses the optional Python
service and its explicit developer model setup. No public Python host or new
Docker execution is claimed.

Open [RoomPlanner.html](../RoomPlanner.html) or
[ArrangementComparison.html](../ArrangementComparison.html) after cloning, or
use their GitHub Pages URLs. For a report rebuild:

```text
python scripts/build_standalone.py
python scripts/build_arrangement_comparison.py --development docs/arrangement_improvement/development_v2 --holdout docs/arrangement_improvement/holdout --selection docs/arrangement_improvement/selection.json
```

See [ARRANGEMENT_IMPROVEMENT.md](ARRANGEMENT_IMPROVEMENT.md) for exact fresh-output
benchmark reproduction commands and [ARRANGEMENT_PROTOCOL_REVIEW.md](ARRANGEMENT_PROTOCOL_REVIEW.md)
for the independent audit. Repeating the published test is reproduction of an
already inspected task set, not another unseen evaluation.

## Public release verification

Release commit `b92e1097615de15ea0a246e064bb862273243db0` was pushed to the
authorized public repository. GitHub Pages [build 47640910053](https://github.com/wodoa44-dot/TermProj_infgi/actions/runs/47640910053)
completed successfully. Direct public HTTP checks returned 200 and byte-for-byte
local matches for the current app, standalone comparison, before snapshot,
selected optimizer and final summary. Their exact observed hashes are retained
in [public_delivery.json](arrangement_improvement/public_delivery.json).

The published comparison rendered the real paired geometry and preserved the
development failure, final passes and direct independent-access exceptions.
The published app also completed a fresh 5 by 4 m measured-room smoke check:
bed plus desk, supported `keep 0.6 m walkway`, three candidate layouts,
two of two requests placed, and 0.60 m applied walking width. Its observed
0.13 s browser call is only this simple smoke check, not the paired benchmark.
Missing wall and Door regions were explicitly unevaluated. No saved user layout
was overwritten. Public tabs for the app and comparison were retained.
