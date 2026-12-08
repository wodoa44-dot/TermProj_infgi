# Native-data adaptation: reproduction and measured limits

Open [the paired HTML comparison](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerAdaptation.html)
or [the native-data planner preview](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerAdapted.html).
Both embed their sample images, recorded outputs, scripts and styles. Browser
use requires no installation, API key, ChatGPT account or separate download.
The planner preserves independent left-settings scrolling, explicit suggestion
preview/application, measured scale and all existing geometry constraints.

The original [pretrained planner](../../RoomPlanner.html), [v1 learned planner](../../RoomPlannerLearned.html),
[SKv4 study](../gate_learning/RUNNING.md), and old compact weights are preserved.
No neural model executes inside the HTML. New photos require the optional
prepared Python service; the browser layout search itself runs locally.

## What was measured

All arms use identical native PNG pixels, original SVG labels, shared frozen
backbone evidence, max-side768 without upscaling, four semantic rotations,
HAWP512, the same graph-guarded decoder and the same metric implementation.
These results are before polygon export. Wall IoU measures class2; structural
F1 uses classes2+8 at 0.01 of the work-grid diagonal.

| Cohort / metric | Pretrained reference | Previous trained v1 | Data aligned | Anchored, selected |
| --- | ---: | ---: | ---: | ---: |
| Original3, macro Wall IoU | 77.33% | 70.19% | 75.78% | 76.76% |
| Original3, centerline F1 | 98.20% | 97.43% | 97.48% | 97.94% |
| Original3, junction F1 | 42.11% | 32.31% | 42.95% | 44.21% |
| Fresh20, macro Wall IoU | 75.62% | 71.45% | 75.88% | 76.15% |
| Fresh20, pooled Wall IoU | 74.32% | 70.45% | 75.29% | 75.43% |
| Fresh20, centerline F1 | 95.04% | 96.07% | 95.89% | 95.78% |
| Fresh20, junction F1 | 38.65% | 26.46% | 34.62% | 38.63% |

V2 improves all3 diagnostic Wall IoUs over v1, but each remains below the
reference. Fresh20 gains +0.534 percentage points macro Wall IoU over the
reference (13 wins/7 losses). The descriptive paired bootstrap95% interval is
[-0.285,+1.574] percentage points: it does not establish population superiority.
V2 vs v1 gains +4.701 points (19 wins/1 loss), interval [+3.407,+6.014].
Fresh20 centerline F1 is slightly below v1; junction F1 is slightly below the
reference. No across-the-board improvement is claimed.

The 3 original plans had already been inspected and motivated the diagnosis.
They are reused development checks. The fresh20 IDs exclude all recorded prior
evaluations and every v1 cohort ID, and were fixed before optimization.
Checkpoint/arm selection used only the original16 validation identities.
The selected anchored checkpoint is joint epoch6. Actual native CNN, HAWP
dense-head and Gate parameter changes are recorded in anchored_training.json.
Both pretrained backbones and the HAWP sparse verifier stayed frozen.

The main reference URL remains unchanged. The separately labeled v2 preview is
available alongside it; deployment is not a new accuracy claim.

## Data and source verification

- Image mirror: [v1nz/cubicasa5k-yolo](https://huggingface.co/datasets/v1nz/cubicasa5k-yolo),
  pinned revision ecb65e025d2aa2691c81aa4cd31364b422bce74b.
  Its publisher splits and YOLO labels are not used.
- Labels and fallback images: [official CubiCasa5K Zenodo archive](https://zenodo.org/records/2613548).
  Verified206 byte ranges, official ZIP member CRC/size and extracted SHA256s.
  The complete5.47GB archive checksum was not independently computed.
- 83 images exactly match official members through HF; 17 mismatches use the
  official PNG instead. No plan is selected/excluded based on model accuracy.
- Original model.svg masks and native13 typed junctions come from the preserved
  official House parser. There are no SKv4 graph-ribbon targets in v2.
- Same64 training and16 validation identities as v1; same12 Gate +8 joint epochs,
  seed2039, optimizer schedules and original supervised-loss coefficients.
  The HAWP line target is rasterized at its output grid to retain thin lines.
- Data alignment changes resolution/raster domain and target conventions
  together; it does not isolate those factors. The second native-data arm
  adds only the declared correct-pixel/junction anchor penalty.
- Dataset/derived artifacts retain CC BY-NC-SA4.0; official model/source terms
  also apply. See ../../THIRD_PARTY_NOTICES.md.

Full model explanation notes remain private outside Git, as requested.
This guide provides reproduction commands and measurement scope.

## Optional inference, without retraining

From a checkout, prepare the two official base checkpoints:

```sh
python -m venv .venv
# Activate the virtual environment for your shell.
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
ROOM_PLANNER_DEVICE=cuda python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Use the CPU/Windows requirements files instead on supported CPU environments.
Open http://127.0.0.1:8000/RoomPlannerAdapted.html.
The request profile is /api/floorplan/analyze?model_profile=adapted.
The existing learned_joint profile still runs v1. Uploads are temporary and
deleted; the service does not download model weights during inference.

The committed assets/adaptation_v2/anchored.npz is about2.16MB. It contains
learned fusion weights and changed native-head offsets, not both original
backbones. data_aligned.npz retains the selected Gate-only control.
All weight/source identities are in assets/adaptation_v2/manifest.json.
V1 assets/gate_pilot/gate.npz and joint.npz first appeared in commit d0a4add and
are unchanged, as checked in v1_reference.json.

## Reproduce the fixed native-data experiment

Use an isolated parent workspace with this repository as its child. Downloaded
data, caches and full checkpoints are written below that parent. In the actual
run this was /home/work/AIDC/RoomPlanner_Gate_20261207/TermProj_infgi.

In a **new isolated checkout**, first archive the recorded study and weights.
This keeps the checked-in selection from being mistaken for a newly trained
checkpoint and preserves every original measurement:

```sh
mkdir ../native_v2_recorded_artifacts
cp -a docs/adaptation_v2 ../native_v2_recorded_artifacts/study
mv assets/adaptation_v2 ../native_v2_recorded_artifacts/weights
mv docs/adaptation_v2/selection.json ../native_v2_recorded_artifacts/selection.json
```

Then run:

```sh
python -m floorplan_backend.adaptation_v2.restore
python -m floorplan_backend.adaptation_v2.source_data
python -m floorplan_backend.adaptation_v2.features --partition development
python -m floorplan_backend.adaptation_v2.train --arm data_aligned
python -m floorplan_backend.adaptation_v2.train --arm anchored
python -m floorplan_backend.adaptation_v2.artifacts export
python -m floorplan_backend.adaptation_v2.diagnose
python -m floorplan_backend.adaptation_v2.evaluate
python scripts/build_adaptation_release.py
python scripts/check_final_web_layouts.py --manifest dist/data/adapted_samples.json --output docs/adaptation_v2/layout_validation.json --prefix adapted
python -m pytest -q
npm ci
npm test
```

restore rehydrates exact committed PNG/SVG/label hashes on a clean checkout.
source_data verifies the existing cohort; it preserves completed data.
Training refuses to overwrite an existing run. Artifact export preserves
existing weights and rejects conflicting selections. Use a fresh isolated
checkout for a full rerun and preserve the original reports/artifacts before
publishing a changed result. New runs are not guaranteed bitwise identical
across devices or CUDA math settings.

Two source branches were actually restored into an empty isolated folder;
PNG, SVG and regenerated label SHA256s matched. This is a2-plan data-restoration
smoke check, not a clean package installation or a full100-plan independent rerun.
The recorded environment is Python3.10, torch2.5.1+cu121, one CUDA GPU, FP32
tensors with actual TF32/runtime settings in each training report.

The original3 diagnostics additionally need:
python -m floorplan_backend.adaptation_v2.diagnose
before evaluate/build on a fresh checkout, to create the shared3-scan caches.
This uses preserved v1 portable weights and never changes v2 selection.
Add this command before the final evaluate command above.

## Evidence files

- diagnosis.json: 8 branch ablations, raw/final metrics and true/false edits.
- selection_plan.json / protocol.json: predeclared IDs, losses and decision rule.
- manifest.json: every native source member, SHA256 and label provenance.
- data_aligned_training.json / anchored_training.json: all40 epoch records,
  validation decisions, runtime, gradients and actual parameter deltas.
- selection.json: validation-only frozen checkpoint identities.
- results.json, diagnostic3.json, freshTest20.json: all four arms, all23 scans,
  protected-opening checks and paired uncertainty.
- web_release.json / standalone_build.json: exact embedded HTML/prediction hashes.
- layout_validation.json: independent collision/front-use/walking oracle on
  9 actual v2-derived arrangements. The image width10m is an explicit test
  assumption; hinges remain unknown. This is not measured building geometry
  or an ergonomic/layout ground-truth benchmark.
