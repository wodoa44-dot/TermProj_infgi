# Preserve wall IoU and refine junction heatmaps

Open [WallPointRefinement.html](https://wodoa44-dot.github.io/TermProj_infgi/WallPointRefinement.html).
One English HTML embeds 23 actual scans, six visual comparisons, all 12 measured
arms, ground truth, learning curves and paired changes. It works offline after
saving; no account, OpenAI API, runtime asset request or separate weight download.
The page is precomputed evidence, not live browser inference.

All historical planners, source, weights and reports remain unchanged.
The previous single-model and junction-repair reports remain public.
No private model-explanation file or presentation slide is committed.
The default Room Planner is not replaced.

## Architecture and measured scope

The entire existing v2 anchored wall expert stays frozen: native heads, spatial
Gate, its old junction hints and the final graph decoder. A new point branch
shares the original frozen encoder features but cannot update this expert.

The point prior is the maximum of the official CNN's 13 typed junction logits.
Its sigmoid maximum and native detected points exactly reproduce the original
pretrained point reference. The new branch predicts binary confidence, not
improved junction-type classes. Affine-only controls expose confidence
recalibration. CNN-only and CNN+HAWP spatial controls test the added features.

The selected fusion_scaled_keep branch has 17,092 trainable parameters:
CNN and HAWP 1x1 projections, a spatial sigmoid gate, a small convolutional
residual head and two affine calibration parameters. The residual head starts
at zero, exactly preserving the official point prior at epoch0.
The wall expert never receives its output.

This is two explicitly separated recognition outputs: preserved walls and a
refined point heatmap. It does not establish improved wall topology, and the
new points do not drive the final wall graph or furniture placement.

## Scale-aware supervision

The earlier Gaussian used sigma1.5 native pixels regardless of drawing size.
The metric uses normalized128 coordinates, so this can penalize near-correct
peaks on larger scans. The new target keeps every same annotated center and
uses sigma1.5 in normalized128 coordinates, scaled separately by width/height.

The detection threshold0.5, native3-pixel NMS, normalized coordinate conversion,
one-to-one matching and1%128-diagonal tolerance remain unchanged. Metric truth
is not broadened. Fixed-width controls remain in the comparison.

Every point branch starts from the official prior. The same64 training and16
validation identities, original PNG/SVG annotations, seed2039, batch1 and12
epochs are used. AdamW, weight decay1e-4, clip5, point LR3e-4; affine controls
use LR1e-3. Positive focal weights1/2/4 and teacher retention0.02 at official
confidence>=0.7 are declared in protocol.json before training.
No backbone, wall parameter, HAWP HAT/offset head or final verifier is trained.

Validation selects the highest native-grid point F1 across all declared arms
and epochs0..12, then smaller parameter count/declared order/earlier epoch.
It selects fusion_scaled_keep epoch4:66.12% official→67.33% validation F1.
No test or original3 image/label is loaded by train() or selection.

An initial affine run failed at validation epoch12 because precision is
undefined when no point is detected. protocol_initial.json and the interrupted
run remain preserved. The fix excludes undefined precision from its macro
summary; F1, loss, hyperparameters and selection stay unchanged. All eight
arms restart under runs/wall_point_refinement_v2 before benchmark inference.
The completed12 epochs are retained privately for each arm.

## Actual matched results

Final Wall IoU uses original-resolution masks. Native point F1 is mean per-scan
binary detection F1 under the unchanged metric. This is the reused test20.

| Model | Final Wall IoU | Native point F1 | 128-resampled point diagnostic |
| --- | ---: | ---: | ---: |
| Official pretrained system | 75.62% | 68.26% | 63.23% |
| Preserved v2 anchored | 76.15% | 0.75% | 0.00% |
| Previous repaired fusion | 75.90% | 61.41% | 35.60% |
| Frozen v2 wall + official prior | 76.15% | 68.26% | 63.23% |
| CNN-only point correction, scaled | 76.15% | 73.50% | 73.03% |
| Selected CNN+HAWP correction | 76.15% | 73.69% | 66.91% |

The selected model preserves v2 centerline95.78% and skeleton-junction38.63%.
Every one of23 scans has0 changed final room pixels and0 changed icon pixels,
with identical wall logits and old graph-decoder junction hints.
This is stronger than an unchanged aggregate IoU.

On original3, pretrained native point F1 is78.61%, previous repair72.51%,
selected84.16%. Final Wall IoU remains exactly the existing v2 value76.76%.
Against the official prior, test20 has15 wins/3 ties/2 losses in point F1:
mean+5.43pp, descriptive paired-bootstrap95% interval[+2.88,+8.29]pp.

Most recovery from v2's0.75% comes from restoring a strong pretrained point
prior while separating the wall task. The matched prior control isolates the
additional learned gain of5.43pp. Affine controls reach only64.97%/65.45%
test native F1. Fixed-width fusion selects unchanged epoch0.
Adding HAWP over the CNN-only point control gains only0.19pp on this test20;
CNN-only is slightly better on original3 and on the resized diagnostic.
No uniform or population-level HAWP advantage is claimed, and no model was
switched after seeing test values.

The primary metric runs NMS before resampling. The old resized metric is
retained. Resampling a maximum binary prior and resampling13 typed probability
maps are different operations; the matched official-prior control is included.
The selected model exceeds the original reference on both reported point tracks.

## Public weights and actual new-image inference

The eight new NPZs in ../../assets/wall_point_refinement contain complete,
small FP32 point-head states; reconstruction matches selected checkpoints
bit-for-bit. Large official backbones are not embedded or redistributed here.
The wall expert uses its unchanged assets/adaptation_v2/anchored.npz.
Existing model/source/data notices apply; see ../../THIRD_PARTY_NOTICES.md.

Python3.10/torch2.5.1+cu121 is the measured GPU runtime. One-time optional
Python setup and inference:

~~~sh
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python -m floorplan_backend.wall_point_refinement.predict \
  --image ../floorplan.png --output ../private/refined_points.npz --device cuda
~~~

Use --device cpu for CPU inference; CPU latency was not measured.
Output stays below the isolated AIDC project's parent, and existing output
files are rejected. The NPZ contains original-resolution room/icon masks,
the refined point probability map and normalized128 point coordinates.
The HTML report requires none of this setup.

Official sources/checkpoints and hashes:
[CubiCasa5K source](https://github.com/CubiCasa/CubiCasa5k/tree/c34440266665a11f4484eb06cd2e4b7d72ad76c1),
[CNN weights](https://drive.google.com/uc?export=download&id=1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK),
[HAWP source](https://github.com/cherubicXN/hawp/tree/92ae446875ef9296fc95de7313519aabd638ebb5),
[HAWP weights](https://github.com/cherubicXN/hawp-torchhub/releases/download/HAWPv3/hawpv3-imagenet-03a84.pth).
CNN SHA256 dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2;
HAWP SHA256 b722673e5f8de6b8a5fc44b560a96f97cafa367f8958f436d2e93c74f0619dc1.
Original PNG/SVG data: https://doi.org/10.5281/zenodo.2613548;
the unchanged64/16/20 identity/hash manifest is ../adaptation_v2/manifest.json.
Dataset previews/annotations retain CC BY-NC-SA4.0 and original attribution.

## Full rerun in a NEW child checkout below AIDC

Keep existing work/runs. In a fresh checkout, its parent stores data,
frozen encoder features, full private checkpoints and logs.
Archive this study's recorded outputs, preserving its protocol and all old
studies. This prevents mixing recorded selections with newly learned states.

~~~sh
mkdir -p ../recorded_wall_point_refinement
cp -a docs/wall_point_refinement ../recorded_wall_point_refinement/study
mv assets/wall_point_refinement ../recorded_wall_point_refinement/weights
mv docs/wall_point_refinement/selection.json ../recorded_wall_point_refinement/selection.json
python -m floorplan_backend.adaptation_v2.restore
python -m floorplan_backend.adaptation_v2.features --partition development
python -m floorplan_backend.wall_point_refinement.study prepare
for arm in affine_fixed affine_scaled cnn_scaled fusion_fixed fusion_scaled_w1 fusion_scaled_w2 fusion_scaled_w4 fusion_scaled_keep; do
  python -m floorplan_backend.wall_point_refinement.study train --arm "$arm"
done
python -m floorplan_backend.wall_point_refinement.study select
python -m floorplan_backend.adaptation_v2.features --partition test
python -m floorplan_backend.wall_point_refinement.restore
python -m floorplan_backend.wall_point_refinement.evaluate
python -m scripts.verify_wall_point_runtime
python -m floorplan_backend.wall_point_refinement.report
python -m scripts.verify_wall_point_assets
npm ci
node scripts/verify_wall_point_report.cjs
python -m pytest -q
npm test
~~~

The restore helper creates missing original3 SVG/label/features and historical
reference prediction caches outside Git; it never rewrites old JSON reports.
Historical arrays are checked against the immutable published measurements.
Training refuses existing run directories; selection refuses an existing
selection file. All578 historical tracked files except README are protected.
Training on a different runtime is not guaranteed bitwise identical.
A second-device clean installation/full rerun was not performed.

## Verification

316 Python tests passed,6 skipped;16 existing JavaScript tests passed.
All eight public point states restore exactly. Three fresh original-image
inferences match cached features/probabilities/structures exactly.
The actual CLI was exercised. A one-image reference-cache restoration smoke
test rebuilds all three reference outputs in an empty private directory.
414 embedded overlays match actual output arrays;69 cohort/case/view DOM
combinations and all six model options pass with explicit image/canvas mocks.
browser_validation.json records actual point/wall overlays, native keyboard
cohort/view controls, visible measurement JSON, zero console errors, and
independent desktop sidebar scrolling. A temporary1280x720 viewport was reset
to the normal319x546 view after the responsive check.
