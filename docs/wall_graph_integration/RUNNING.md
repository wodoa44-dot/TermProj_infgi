# Refined junctions now drive wall graph restoration

Open [WallGraphIntegration.html](https://wodoa44-dot.github.io/TermProj_infgi/WallGraphIntegration.html).
This English, standalone HTML embeds all23 actual drawing previews, five visual
graph arms, six measured arms, final wall masks, native confidence maps and
actual vector nodes/edges. No account, API, CDN, Python installation or separate
asset download is needed to inspect it. The desktop settings column scrolls
independently. The page contains precomputed evidence, not browser inference.

All previous planners, model weights, source, comparisons and measurements are
preserved. The default furniture planner is not replaced. No slide or private
model-explanation file is included.

## What changed

The preceding wall_point_refinement model exposed a refined binary point map,
but deliberately kept the wall decoder on the old v2 typed junction hints.
This integration actually changes those decoder inputs, while freezing both
neural outputs and every weight.

The official CNN's13 typed logits retain their relative orientation offsets.
For typed logits T and selected binary logit b:
projected = T + (b - max_channels(T)).
Thus max_channels(projected)=b, and orientation argmax/offsets are preserved.
This stage does not train junction types or a new Gate.

The resulting13 channels pass through the unchanged graph_guarded decoder:
typed line hypotheses, semantic wall support, fragment review and gap repair.
Final vector lines are clipped to a3x3 dilation of predicted wall/railing,
split at a3x3 dilation of predicted doors/windows, and checked again against
their exact1-pixel Bresenham raster. Supported edges shorter than2 work pixels
are omitted. Nodes have actual IDs and degree counts; scores alone never count
as a changed graph. Estimated widths are work-image pixels, not physical units.

The selected profile is alpha1 / scope all / extra guard none.
"None" refers only to the additional candidate guard; every original graph,
wall and opening guard remains active. Raw full replacement equals the selected
arm, and is explicitly retained as a duplicate diagnostic control.

## Fixed comparison and selection

The existing64/16/20 identity/hash manifest, original PNG/SVG labels, max-side768
work grid, four semantic rotations, HAWP512 preprocessing, frozen checkpoints
and metric tolerances are unchanged. Selection uses only validation16.
Twelve declared profiles vary alpha0.5/1, all/wall scope and three extra guards.
Feasibility requires mean validation Wall IoU nondecrease, unchanged icons,
no new wall in predicted openings, unchanged direct neural points, graph
centerline nondecrease and an actual changed edge geometry. Rank is
0.6 graph-centerline F1 +0.4 graph-node F1, then Wall IoU and declared order.

All12 profiles are recorded, not only the winner. Validation mean Wall IoU
changes76.7591%→76.7683%, vector centerline7.20%→84.06%.
Validation wall-mask centerline has a small decline94.2619%→94.2542%.
No all-metric improvement is claimed. Test20/original3 do not select the profile.

The initial GPU attempt failed before candidate measurement because cached
typed priors were on CPU. Device/dtype alignment was fixed and tested before
restarting the search. protocol_initial.json, the amendment and the failed log
are retained; no profile, threshold, metric or selection criterion changed.

## Actual results: reused fixed test20

Macro per-drawing means; the two forms of centerline F1 are different objects.

| Decoder input | Wall IoU | Wall-mask centerline F1 | Vector centerline F1 | Vector-node F1 |
| --- | ---: | ---: | ---: | ---: |
| Before: old hints, refined points detached | 76.1498% | 95.7759% | 1.90% | 2.72% |
| Matched official point confidence | 76.1533% | 95.7869% | 81.22% | 47.65% |
| After: refined point confidence | 76.1634% | 95.8118% | 84.04% | 48.38% |
| Zero graph-input intervention | 76.1498% | 95.7759% | 0.00% | 0.00% |
| Shifted graph-input intervention | 76.1523% | 95.7761% | 32.85% | 14.71% |

Native neural point F1 stays73.6913% in every arm. All23 probability arrays
are bitwise identical to the preceding study. No new neural training occurred.
Historical pretrained68.26%, v2 and all earlier CNN-only/HAWP-only comparisons
remain in WallPointRefinement.html, JunctionRepair.html and ModelAblation.html.

The large graph gain mainly activates a strong point source. Refined vs matched
official confidence adds2.83pp vector centerline F1 (12 wins/3 ties/5 losses;
descriptive paired-bootstrap95% interval[+0.83,+4.94]pp).
Vector-node gain is0.73pp, interval[-0.20,+1.84]pp: this does not establish
uniform node improvement. Final-wall gain vs the immediately preceding model
is only0.01358pp. Wall recognition was already strong.

The selected graph changes actual edge geometry on20/20 test drawings and3/3
diagnostics. Zeroing or shifting the graph input changes geometry on all23
drawings. These are input interventions, not separately trained models.
Wall pixels also change; per-case counts, zero/shift controls and independent
opening/support checks are retained in results.json.

Original3 vector centerline changes3.13%→86.14%; direct point F1 stays84.16%.
Its wall IoU changes76.758485%→76.758201%, a−0.000285pp mean decline.
Two individual drawings decline slightly. Strict per-drawing or original3 mean
nondecrease is not achieved; do not round this into exact preservation.

This is one reused benchmark, not independent population evidence. Connected
graph nodes include split endpoints and differ from heatmap NMS detections or
mask-skeleton junctions. The former wall-mask centerline was already95.78%.
No furniture-placement improvement is inferred from these recognition results.

## New-image inference, without retraining

Measured environment: Python3.10, torch2.5.1+cu121, CUDA, existing GPU requirements.
Inside a child checkout below your isolated AIDC project:

~~~sh
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python -m floorplan_backend.wall_graph_integration.predict \
  --image ../floorplan.png --output ../private/wall_graph.npz --device cuda
~~~

Use --device cpu for the same inference path; CPU latency is unmeasured.
Outputs stay below the checkout's parent; existing NPZ/JSON/SVG paths are
rejected. NPZ contains original room/icon masks, unchanged neural point map,
actual decoder-input probabilities and graph raster. Sidecars contain actual
connected .graph.json and .graph.svg. Ground truth is not used for inference.

No new weights are required. The unchanged selected point NPZ is
assets/wall_point_refinement/fusion_scaled_keep.npz
(SHA256 f6939087ca354baa9e86a55dd39215144b24666d90c2a549c6ec2a3abb201b1d).
The frozen wall expert remains assets/adaptation_v2/anchored.npz.
Official source/checkpoint links and exact hashes are in
[the preceding inference guide](../wall_point_refinement/RUNNING.md#public-weights-and-actual-new-image-inference)
and [third-party notices](../../THIRD_PARTY_NOTICES.md).
Original data: [CubiCasa5K, Kalervo et al.2019](https://doi.org/10.5281/zenodo.2613548),
CC BY-NC-SA4.0. PNG preview compression does not affect measurements.

## Reproduce in a NEW child checkout below AIDC

Keep the recorded protocol and all older studies unchanged. Archive this
stage's recorded outputs before a new calibration/evaluation. Do not rerun
older evaluate/diagnose commands that overwrite preserved reports.

~~~sh
mkdir -p ../recorded_wall_graph_integration
cp -a docs/wall_graph_integration ../recorded_wall_graph_integration/study
mv docs/wall_graph_integration/selection.json ../recorded_wall_graph_integration/selection.json
python -m floorplan_backend.adaptation_v2.restore
python -m floorplan_backend.adaptation_v2.features --partition development
python -m floorplan_backend.wall_graph_integration.study calibrate --device cuda
python -m floorplan_backend.adaptation_v2.features --partition test
python -m floorplan_backend.wall_graph_integration.restore --device cuda
python -m floorplan_backend.wall_graph_integration.evaluate --device cuda
python -m scripts.verify_graph_integration_runtime
python -m scripts.verify_graph_integration_cli
python -m floorplan_backend.wall_graph_integration.report
npm ci
node scripts/verify_graph_integration_report.cjs
python -m scripts.verify_graph_integration_assets
python -m pytest -q
npm test
~~~

Restoration creates only missing private reference arrays and original3 labels;
it validates historical point scores and never rewrites older reports.
Only the graph selection must be absent to calibrate. Other stage outputs are
regenerated after that frozen selection. New device/math settings may fail the
strict bitwise reproduction checks; such a failure must be investigated,
not silently accepted as unchanged evidence. A full clean-machine rerun was
not performed in this stage. A new private one-case restoration smoke check
matched both historical point and wall arrays and preserved existing outputs.

Actual verification:333 Python tests passed,6 skipped (six pre-existing
warnings);16 existing JS checks passed. Three fresh full image-inference
passes reproduced evaluated room and graph rasters exactly. All138 exported
graphs were independently rasterized through their node IDs; all opening and
wall-support violation counts were zero. CLI SVG coordinates were checked
against exported edges. The HTML audit compares every embedded mask/input map,
all115 displayed graphs and all299 embedded images to measured arrays.
JSDOM tests cover92 case/view combinations with explicit canvas/image mocks;
they are not visual-browser proof. Live browser evidence is recorded separately.

Key evidence: protocol.json, protocol_initial.json, validation_search.json,
selection.json, results.json, runtime_validation.json, cli_validation.json,
restore_validation.json, validation.json, report_build.json, dom_validation.json
and browser_validation.json after public browser verification.
