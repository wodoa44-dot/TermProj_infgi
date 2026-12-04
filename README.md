# Room Planner

EF2039 AI Model to User Application: real CubiCasa5K floorplan segmentation,
measured furniture editing and constrained automatic arrangement.

## Open without installation

- [Run Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html).
- Open **RoomPlanner.html** after cloning. Sample images, predicted geometry,
  layout search and required browser libraries are embedded. No ChatGPT login,
  API key, Python, npm or separate asset download is required for browser use.
- `Fieldwork.html` and the root index redirect to the same Room Planner.
- `dist/index.html` is the multi-file application. All its assets are in Git.

The current project contains Room Planner only. Prior development remains in
Git history; historical files are not copied into the current application.

## Workflow

1. Choose one of three real CubiCasa predictions, upload a floorplan, or create
   a rectangular room from measured dimensions.
2. Calibrate two points against a known length. Physical scale is never guessed.
   Correct rooms, walls, door-clearance areas, windows and fixed fixtures.
3. Add furniture and edit dimensions, copies, assigned room, allowed rotation
   and placement preference. Lock a reviewed item's position and rotation to
   keep it fixed while arranging other furniture. Unlock it before moving it.
4. Generate up to three distinct feasible alternatives: space, circulation and
   balance. Hard constraints exclude room holes/exterior, walls, doors, fixed
   fixtures and furniture collisions. Walking BFS checks full-width squares
   and swept edge rectangles in the room/door polygon union.
5. Review scores, walking routes and unplaced requests. A bounded search may
   find fewer alternatives; this is not a proof of infeasibility.
6. Edit/rearrange, orbit/zoom the projected 3D view, save/load locally, restore
   exported JSON, or export self-contained 2D SVG. Generated scores and
   unplaced requests are retained in saved optimization records.

Supported English grammar: `desk near window; bed in bedroom; keep 0.6 m walkway`.
Preferences: `near window`, `against wall`, `centered`. Unsupported clauses are
reported. This explicit parser is not an LLM/VLM. Furniture heights are
illustrative. Predicted geometry and scale must be reviewed; door swings and
unrecognized obstacles require manual clearance regions.

To retain a preferred position, select the item and enable **Lock position and
rotation**. Generate arrangements again to place the remaining furniture around
it. Invalid locked positions stop generation with a reason; they are never
silently moved or dropped. Dimensions remain editable and may require another
placement check. Copies start unlocked. Windows and fixed fixtures are shown in
the plan-area overlay; fixtures block both furniture and walking routes.
Changing geometry, scale, furniture or requirements invalidates previous
arrangement scores and application buttons until arrangements are generated again.

## Actual model and evidence

The original **CubiCasa5K hg_furukawa_original** source and official pretrained
checkpoint execute on CPU. Input is a normalized RGB tensor; the 44 output
channels contain 21 junction heatmaps, 12 room logits and 11 icon logits.
Masks become room/wall/door/window/fixture polygons in original-image pixels.
Furniture placement is downstream application geometry, not a model prediction.
No training, fine-tuning or generative VLM is claimed.

Fixed evaluation: the first three original samples in the official 400-image
test split, compared against their original SVG annotations. Measured room
mIoU **0.643775**, icon mIoU **0.604836**, door IoU **0.625563**. This small
subset is not a complete benchmark or a furniture-layout quality measurement.
The checkpoint and architecture are unchanged; a documented NumPy 2 scalar
compatibility adjustment affects only the annotation parser.

Independent Shapely verification covers 12 returned layouts and 125 continuous
0.5 m route corridors: no recorded furniture/corridor violations. The test
calibration of actual plans assumes image width 10 m solely for validation;
it is not a real physical measurement. No accessibility certificate, global
optimum or furnished-scene ground truth is claimed.

- [Model input/output and inference analysis](docs/MODEL_ANALYSIS.md)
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
python scripts/prepare_all.py
python dev_server.py
```

Windows: use `python -m venv .venv`, activate `.venv\Scripts\Activate.ps1`
and install `requirements-windows.txt` (Python 3.14 validated). Open
<http://127.0.0.1:3000>. Model downloads are explicit developer setup; inference
never downloads missing weights silently. Checkpoint URL/hash and original
data acquisition are documented in `floorplan_backend/README.md`.

When HTML and the service use different hosts, configure exact allowed origins
in `FIELDWORK_ALLOWED_ORIGINS` and enter the service address in the app.

## Reproduce and package

```bash
python -m pytest -q
node tests/test_geometry.cjs
node tests/test_optimizer.cjs
node tests/test_layout_restore.cjs
node tests/test_furniture_locks.cjs
node scripts/validate_layouts.cjs
python tests/test_layout_shapely.py
node scripts/validate_locked_layouts.cjs
python tests/test_locked_layout_shapely.py
python scripts/build_standalone.py
```

No Node packages are needed for these browser tests. Model API tests use actual
prepared checkpoints; missing assets cause explicit skips. Geometry fixtures
are labeled synthetic. Browser/layout checks and model accuracy are separate.

Optional Docker configuration:

```bash
docker compose up html
docker compose --profile inference up --build inference
```

HTML is served on port 8080; inference on 3000. The inference build explicitly
downloads the checkpoint and evaluation samples. Docker was unavailable on
the validation machine, so its configuration is supplied but not build-tested.

## Attribution and course submission

CubiCasa dataset: CC BY-NC-SA 4.0. Source/model repository: CC BY-NC 4.0.
The included floorplan adaptations retain noncommercial/share-alike conditions.
Polygon clipping and bundled dependency notices are included in Git and the
single-file HTML. Keep meaningful Git commits and record actual team work.
Code, comments and UI are English. The team must prepare its own course slides;
no presentation deck is generated here.
