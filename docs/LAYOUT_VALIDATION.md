# Layout validation, December 1, 2026

The optimizer was run against all three actual CubiCasa model-predicted plans,
plus a synthetic fixture with known rectangular geometry. On actual plans the
image width was explicitly assumed to be10m solely for this test. No real
physical measurements or furniture-layout ground truth were available.
Three items (2x0.9m sofa,1.2x0.6m desk,0.5x0.5m chair) were assigned to the
largest predicted living room, with rotation enabled and0.5m walking-width
checks. Seed2039 and24 restarts were used. Each sample produced one spatial,
one circulation and one balanced alternative with three placed items.

| Actual predicted plan | Distinct alternatives | Placed per alternative | Unplaced | Measured search time |
|---|---:|---:|---:|---:|
| CubiCasa01 |3|3/3|0|397ms |
| CubiCasa02 |3|3/3|0|377ms |
| CubiCasa03 |3|3/3|0|303ms |

These timings describe one execution on this Windows machine and the bounded
24-restart test, not guaranteed browser latency. `docs/layout_validation.json`
contains exact plans, test inputs, placements, scores, routes, grid-step size,
unplaced reasons and search budgets for reproduction.

An independent Shapely/GEOS oracle reconstructs rotated furniture polygons
without importing or translating the JavaScript predicates. It verifies full
room containment including holes, intersections with wall/door/fixed-fixture
polygons, and pairwise furniture collisions. All9 actual returned alternatives
and3 synthetic alternatives pass these exact hard-geometry checks. Five
deliberately invalid cases (outside boundary, room hole, fixed fixture, rotated
exterior crossing, furniture overlap) are correctly rejected by this oracle.

The independent oracle additionally expands each displayed grid route into a
continuous0.5m-wide corridor. All125 nontrivial routes across the12 alternatives
pass exact containment and obstacle exclusion with zero observed incursions.
The optimizer first unions room/door polygons and subtracts walls/fixtures with
the locally bundled MIT `polygon-clipping0.15.7` runtime. It checks complete
walking squares at grid nodes, complete swept rectangles along every connecting
edge, and furniture intersections against both. This corrects an earlier
corner-sampling shortcut that the oracle exposed. The final exact route
results are in `docs/layout_oracle.json`.

The finite grid can still miss a feasible continuous path, so search failure is
not proof that no real route exists. Geometry and numerical tolerances are not
a physical accessibility certificate. No clearance is inferred from an image
without the user's measured calibration.19 JavaScript checks include a narrow
exterior notch missed by five point samples, adjacent room union, thin static
obstacles between safe endpoints, and furniture blocking only connecting edges.

Raw model contour polygons include7,11,6 invalid/self-touching regions in the
three plans. The independent oracle uses Shapely `make_valid` to interpret these
regions and records the count. The browser clipping runtime explicitly
supports self-touching rings via non-zero winding. Actual physical feasibility
remains conditional on the predicted geometry and the user's corrected scale.
Door opening polygons do not model a full door swing. Baseline disconnected
rooms may remain disconnected. No learned layout-quality accuracy,
accessibility certification, mathematical optimum or proof of infeasibility
is claimed.

Reproduce after the real sample assets are present:

```text
node scripts/validate_layouts.cjs
python tests/test_layout_shapely.py
node tests/test_optimizer.cjs
```

Shapely is already in the Python requirements. The independent oracle requires
no API keys, model downloads or external network access.

The polygon runtime and its full license/dependency notices are included under
`dist/vendor`. It loads before `optimizer.js` in browsers and is required by its
relative local path in Node. Source, exact npm package integrity and local SHA256
are in `dist/vendor/polygon-clipping-provenance.json`. End users need no npm
installation or CDN access.
