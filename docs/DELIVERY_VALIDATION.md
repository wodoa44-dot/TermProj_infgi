# Room Planner-only delivery validation, December 4, 2026

The retained CubiCasa evaluation uses three original test SVGs. Model source,
checkpoint hash, aggregate confusion matrices and original/predicted images
remain available. The model measurements are from December 1, 2026, not
presented as a new December 4 benchmark. Current refactoring preserves the
model, geometry algorithm, layout search and measured results.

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
