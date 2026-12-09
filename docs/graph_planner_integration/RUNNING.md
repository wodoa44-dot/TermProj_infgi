# Refined wall graphs in actual furniture planning

Open [RoomPlannerGraph.html](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraph.html)
and [the complete paired comparison](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraphComparison.html).
Each HTML is self-contained. Sample images, actual predicted geometry, local
browser libraries and code are embedded. No account, API key, ChatGPT, Python
installation or separate download is required for the embedded samples.
The layout optimizer actually runs in the browser. Neural inference does not.

The old RoomPlanner.html, RoomPlannerAdapted.html, every previous model and
comparison remain unchanged.650 tracked historical files are hash-protected.
Private full-model explanations and team preparation notes stay outside Git.
No presentation slide is generated.

## What drives the actual application

An existing selected wall/point model restores a connected wall graph.
The adapter gives each edge its segmentation-derived pixel width, intersects
its strip with exact predicted class2 pixel cells, excludes dilated predicted
door/window regions, and unions supported strips with legacy contour walls.
This retains thin obstacle evidence lost by simplified contour export.
No ground-truth annotation, inferred physical scale or new wall label is used.

The resulting plan.walls is the same active geometry used by footprint
collisions, front-use spaces, walking-square cells and complete swept walking
edges,2D/3D rendering and saved/exported layouts. Orange vector overlays only
explain the source; hiding an overlay does not disable collision constraints.

The unchanged optimizer, usage-geometry and floorplan-method source is embedded.
The app-specific addition provides explicit before/mask-only/graph geometry
choices, a fixed search-seed control, graph visualization and a labeled optional
paired-test request loader. Switching versions preserves furniture, scale,
reviewed swings, front-use rules and manual wall additions; suggestions become
stale and must be regenerated. Preview never changes furniture without Apply.

The independent desktop settings scroll is retained. A separate storage key,
fieldwork-room-layout-graph-v1, protects the preceding planner's saved layout.
Import/export remains schema1 and includes the active graph/version.
The generated app changes only this storage-key literal in embedded app.js;
the original tracked app.js is untouched. This transform is recorded explicitly.

## Actual matched results

Three already-observed original CubiCasa scans; four identical known furniture
requests per scan with0.65m front-use depth; seeds2039/2040/2041;18 restarts,
architectural proposals,0.5m walking width and the same15s worker cap.
Image width10m is an explicit test assumption, not a verified measurement.
Every non-wall polygon and all constraints are identical between arms.

| Active obstacle source | Own-input independent pass | Common updated-graph pass | Four placed | Common route errors | Mean search |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing v2 contours | 27/27 | 18/27 | 27/27 | 18 | 1.90s |
| Refined decoder masks, no graph strips | 27/27 | 18/27 | 27/27 | 18 | 1.90s |
| Refined graph-supported obstacles | 27/27 | 27/27 | 27/27 | 0 | 3.71s |

27 layouts means3 drawings ×3 seeds ×3 distinct objectives, not27 independent
buildings. All9 real-plan calls per arm return3 alternatives and all4 requests.
The raw runs, counts, failures and timing are retained; no arm was switched
after observing the test results. Computation becomes more expensive.

The before layouts were valid against their supplied contours. On cubicasa_02,
routes16/17 of each returned layout's path set intersect the updated obstacle
reference's complete swept walking squares. The new geometry removes those
certification failures. This is a common PREDICTED-geometry comparison, not
proof of ground-truth route safety or population superiority.

Both body and front-use collision counts remain0. Original-resolution SVG
wall pixels inside furniture bodies and front zones are0 in all81 measured
alternatives. That is an extra pixel diagnostic, not an annotated optimal-layout
or ground-truth full-path benchmark. The recognition model is unchanged.

Five preserved synthetic cases cover reviewed hinged doors, opposing doors,
locked furniture and impossible front spaces at all3 seeds. Their27 returned
alternatives pass independent GEOS/analytic-sector checks. The two impossible/
invalid case types correctly return0 alternatives in all6 case-seed calls.
Locked positions, rotations and dimensions are independently verified.
Real model samples have unknown hinges: door-mask clearance applies, and the
user must mark a physical hinge/closed tip before swing checks become active.

## New-image model service

One-time optional environment/checkpoint setup uses the existing public
sources, weight identities and requirements from
[the selected point model guide](../wall_point_refinement/RUNNING.md).
Measured runtime: Python3.10, torch2.5.1+cu121 and CUDA.

~~~sh
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
ROOM_PLANNER_DEVICE=cuda python -m uvicorn graph_server:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000/RoomPlannerGraph.html.
The new endpoint is POST /api/floorplan/graph/analyze; its readiness endpoint
is GET /api/graph-health. Upload validation reuses the existing byte/pixel
bounds and EXIF normalization. Processing is serialized, below the isolated
AIDC project's private folder, and temporary images are deleted on success
and failure. Missing weights return503; no download occurs during inference.
Explicit FIELDWORK_ALLOWED_ORIGINS from the preceding service is supported;
no permissive credentialed CORS is introduced.

Without a server:

~~~sh
python -m floorplan_backend.graph_planner_integration.service \
  --image ../floorplan.png --output ../private/graph_plan.json --device cuda
~~~

Use --device cpu for the same inference path; CPU latency was not measured.
Existing output paths are rejected. Output stays below the isolated checkout's
parent. No new trained weights are needed. The selected point NPZ and frozen
v2 wall NPZ remain unchanged in assets/wall_point_refinement and assets/adaptation_v2.

Fresh full image inference verifies class2 obstacle geometry and connected
graph equality on all3 originals; one actual multipart HTTP request also runs
the real model and verifies cleanup. The API contract tests separately use
explicit model stubs and are not claimed as actual model inference.

The historical bundled non-wall polygons are intentionally preserved from the
preceding planner to isolate graph changes. Live inference recomputes these
layers with the current base extractor and does not exactly match their old
room/door/window/fixture counts. An initial overbroad equality assertion exposed
this; runtime_nonwall_diagnosis.json records it. Only the reproducible wall
component and graph are claimed identical, not the entire historical plan.

## Reproduce without overwriting history

Use a new isolated child checkout below AIDC. Keep original reports/weights.
Keep the committed protocol.json, cases.json and dist/data/graph_samples.json
exactly as recorded. They already contain every fixed placement input; do not
run prepare or regenerate the timestamped sample manifest for an exact rerun.
The optional full recognition/data rerun is documented separately in
[the graph reproduction guide](../wall_graph_integration/RUNNING.md).

~~~sh
mkdir -p ../recorded_graph_planner
cp -a docs/graph_planner_integration ../recorded_graph_planner/study
mv docs/graph_planner_integration/raw_runs.json ../recorded_graph_planner/raw_runs.json
mv docs/graph_planner_integration/runs.ndjson ../recorded_graph_planner/runs.ndjson
node scripts/run_graph_planner_benchmark.cjs
python -m floorplan_backend.graph_planner_integration.benchmark evaluate
python -m scripts.verify_graph_planner_runtime
python -m scripts.build_graph_planner_release
python -m scripts.build_graph_planner_comparison
npm ci
node scripts/verify_graph_planner_ui.cjs
node scripts/verify_graph_planner_comparison.cjs
python -m pytest -q --basetemp ../private/graph_planner_tests
npm test
~~~

The final asset audit also binds the recorded actual regression log summaries;
its log paths correspond to this measured run. A clean-machine full rerun was
not performed. Different hardware/math settings may fail strict graph equality;
investigate such failures instead of claiming exact reproduction.

Actual validation:350 Python tests passed,6 skipped,6 existing warnings;
16 existing JS tests passed;11 new adapter tests include an actual optimizer
footprint/front rejection;6 API contract tests use explicit stubs. Mocked DOM
integration runs the actual unchanged search, verifies repeated-seed equality,
preview/application, source switching,3D, separate saved state and JSON/SVG
contents. All3 original PNGs,9 geometry versions and81 measured alternatives
are audited. Visual browser evidence is recorded separately.

Source data: CubiCasa5K, Kalervo et al.2019,
https://doi.org/10.5281/zenodo.2613548, CC BY-NC-SA4.0.
See ../../THIRD_PARTY_NOTICES.md for official model/source and library terms.
