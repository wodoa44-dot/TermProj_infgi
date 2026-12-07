# Reproduce the GPU adaptation pilot

Open [RoomPlannerTraining.html](../../RoomPlannerTraining.html) directly for the
embedded 20-image comparison. It requires no installation, runtime download,
ChatGPT account or API key. The current planner and frozen pretrained reference
remain separate. This pilot does not replace the planner's selected model.

## Recorded result

64 training / 16 validation / 20 test scans; seed 2039. Validation selected
Gate epoch 12 and joint epoch 8 before test scoring. Values below are image means.

| Version | Wall IoU | Centerline F1 | Junction F1 |
| --- | ---: | ---: | ---: |
| Pretrained reference | 0.356520 | 0.731783 | 0.160351 |
| Gate only | 0.416864 | 0.776926 | 0.206921 |
| Joint native heads + Gate | 0.424828 | 0.779818 | 0.222466 |

Joint improves Wall IoU on 20/20 images, centerlines on 14/20 and junctions on
18/20. All failures remain in test_results.json and the HTML. Predicted opening
masks are unchanged in all 60 outputs; this does not establish correct true
opening detection. Main structural tolerance is 1% of the image diagonal.

These are corrected graph ribbons from reduced SKv4 scans, not original SVG
semantic labels. Do not compare these numbers directly with earlier original-SVG
scores. Selection bias from the publisher's ink/spur filtering, resolution,
one seed and the 64-image training budget limit the conclusion.

## Environment and inputs

The recorded Backend.AI run used Python 3.10.12, Torch 2.5.1+cu121, a CUDA GPU
with approximately 80 GB, FP32 tensors and unchanged pretrained CUDA math
settings (both TF32 options enabled, cuDNN benchmark/deterministic disabled).
See the actual runtime records. No mixed-precision autocast was used.
Training took about 32 s for Gate and 25 s for joint heads after feature caching;
these exclude downloads, setup, cache creation and initial validation.

Create a dedicated workspace, then clone this repository **inside it**.
All scripts place data, caches and runs in that checkout's parent workspace.
On the original machine all work is under
/home/work/AIDC/RoomPlanner_Gate_20261207.

```bash
git clone https://github.com/wodoa44-dot/TermProj_infgi.git TermProj_infgi
cd TermProj_infgi
bash scripts/run_gate_workspace.sh --setup
bash scripts/run_gate_workspace.sh scripts/prepare_inference.py
bash scripts/run_gate_workspace.sh scripts/prepare_structure_assets.py
bash scripts/run_gate_workspace.sh scripts/prepare_gate_dataset.py
```

Setup uses requirements-gate-gpu.txt, separately from the existing CPU pins.
The recorded backend reused system CUDA Torch in an isolated environment.
The setup wrapper includes a fallback for backend images without ensurepip.
A complete clean installation on another machine has not been certified.

Official model sources and explicit base-weight preparation:

- [CubiCasa5K source](https://github.com/CubiCasa/CubiCasa5k), pinned source and
  official Google Drive weight URL/SHA in THIRD_PARTY_NOTICES.md.
- [HAWP source](https://github.com/cherubicXN/hawp), official release
  [hawpv3-imagenet-03a84.pth](https://github.com/cherubicXN/hawp-torchhub/releases/download/HAWPv3/hawpv3-imagenet-03a84.pth).
- [HF SKv4 dataset](https://huggingface.co/datasets/Tristan12138/cubicasa5k-skv4/tree/d235c00ecc6994c97981330fd9d5a05f83e37d15),
  pinned revision and every download hash in the preparation script/manifest.
  CC BY-NC-SA 4.0; original CubiCasa attribution retained.

## Run the controlled experiment

Use a **fresh experimental clone**. The first command moves the published
reference reports/learned offsets into a private archive in the workspace;
it never deletes them. Frozen data identities and the protocol stay unchanged.
Choose a new run identifier each time.

```bash
bash scripts/run_gate_workspace.sh scripts/start_gate_reproduction.py --run-id reproduce_01
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.cache
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.verify
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.train --stage gate --run-id reproduce_01
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.train --stage joint --run-id reproduce_01
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.evaluate freeze --run-id reproduce_01
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.evaluate test
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.learned export
bash scripts/run_gate_workspace.sh scripts/verify_gate_export.py
bash scripts/run_gate_workspace.sh scripts/build_gate_comparison.py
```

Training cannot load test targets. Checkpoints are selected on validation only.
Feature caches contain real neural outputs, not targets. Test scoring creates
an immutable start marker; do not silently rerun or tune on it. The GPU run's
full selected state is outside Git; portable learned fusion/offset arrays and
their hashes are included in assets/gate_pilot. Official base checkpoints are
obtained separately. Reconstructing offsets can cause float rounding; the
first three training scans had identical final masks after reload.

## Optional new-image inference

After official base assets are prepared, this uses the learned network heads,
not a language-model service. The result is a geometry JSON for review.

```bash
bash scripts/run_gate_workspace.sh -m floorplan_backend.gate_learning.learned infer \
  --stage joint --device cuda --image /path/to/floorplan.png \
  --output ../runs/learned_prediction.json
bash scripts/run_gate_workspace.sh -m pytest tests/test_gate_learning.py -q
node --test tests/*.cjs
```

All outputs must stay under the dedicated workspace. Public HTML is a
precomputed comparison; arbitrary uploaded scans do not run these models in
the browser. Original-resolution original-SVG evaluation, multiple seeds,
larger training and full-backbone fine-tuning remain unperformed.
The private Korean model explanation is outside the checkout and is not committed.

## Replay and validation scope

A second isolated checkout repeated data verification, fresh neural feature
extraction, both training stages, locked test evaluation, weight export and
HTML generation. It reused the prepared Python environment and official
weights, so this is not a clean-install certification. Both selected epochs
remained 12/8. The largest absolute macro metric difference was 0.0002164
(about 0.022 percentage points); 4 Gate and 12 joint test room pixels differed
in total. GPU settings are not bitwise deterministic. See reproduction.json.

The final Python check passed 254 tests with 6 skipped; JavaScript passed
11 test files. Original raw PNG/SVG inputs were not available for rerunning
the old 40-plan benchmark. Cross-platform checks retain exact Wall objects;
non-Wall contours explicitly allow one original pixel and IoU >=0.995. The
measured pretrained Railing difference was one pixel / IoU 0.999198. Frozen
HTML and scientific model/decoder sources were unchanged.

The public HTML was checked in a browser: four scene selections, three output
canvases, target overlay, no console errors, and independently scrolling
settings. The current planner's sidebar also scrolled 0→720 while its canvas
position and document scroll stayed fixed.
