# Single-model training ablation: reproduction and measured scope

Open [ModelAblation.html](https://wodoa44-dot.github.io/TermProj_infgi/ModelAblation.html).
The single HTML embeds all23 scans,11 sets of measured outputs, tables and
interactive overlays. It needs no account, installation, external scripts or
separate weight download. It is a precomputed inference report, not live AI.

This study measures floorplan perception. Furniture layout search is unchanged.
Existing pretrained, v1 and v2 planners, sources, weights and published results
are preserved. Private model-explanation notes are not part of this change.

## What is compared

- CNN-only: official CubiCasa backbone, native conv4_ and final upsample heads.
  No HAWP, fusion Gate, semantic anchor or peer features enter this model.
- HAWP-only: official HAWP backbone, native dense line and final-stack binary
  junction heads. No CNN, CNN masks, wall thickness, room labels or Gate.
- A newly trained CNN+HAWP+Gate control, using the same structural validation
  score as the two single models.
- Each single model before additional training; all four existing reference
  arms evaluated on the same raw common metrics; unchanged historical
  graph-decoded results in a separate table.
- Exploratory HAWP full sparse paths before/after the same head adaptation:
  original HAT, junction-offset proposal, EPD LOIAlign and MLP verification.
  These components are not fine-tuned. Only the already-trained dense/junction
  heads are installed; there is no second HAWP training run for this supplement.

Each new arm starts independently from official pretrained heads. The two
backbones remain frozen. The actual trainable native counts are42,328 for CNN
and775,332 for HAWP. This is partial head adaptation, not full-backbone training.

Same64 training and16 validation identities, original PNG/SVG labels, seed2039,
native learning rate2e-5, AdamW and8x64 native-head updates. Fusion additionally
has12 Gate-only warmup epochs and16,598 fusion parameters. Model-specific native
losses differ because CNN predicts wall area and typed junctions, while HAWP
predicts lines and binary junctions. The native line:junction loss ratio matches
v2. These are strict single-model baselines, not capacity/FLOP-matched proof of
a Gate-only causal effect.

All new final checkpoints are selected among actual native/joint epochs by
validation score0.6 centerline F1+0.4 skeleton-junction F1. Fixed thresholds and
earliest-epoch tie handling are preregistered. No test images or labels are
loaded by the training/selection functions.

The fixed test20 is reused from the earlier experiment and is not newly unseen.
Original3 remains diagnostic only. Common raw evaluation uses the same work
grid, skeletonizer, one-to-one matching and0.01-diagonal primary tolerance.
HAWP line pixels are not wall areas; unsupported Wall IoU is N/A, never zero.
Historical graph-guarded results are separate and retain their original values.

## Findings retained in the report

On fixed test20, CNN-only raw centerline F1 changes94.93%→94.95%, and
skeleton-junction F1 changes33.09%→33.44%. HAWP dense-line output changes
10.93%→77.89% centerline F1. Its original sparse verification path instead
changes60.58%→57.09%: improving the auxiliary line output does not establish
improvement of the full HAWP pipeline. The matched fusion control reaches
95.72% centerline and37.65% skeleton-junction F1.

Direct junction-heatmap detection also regresses. The fixed128-grid diagnostic
is zero for current v2 and the new fusion control. An exploratory native-grid
audit separates probability-resampling effects without changing threshold or
selection; native-grid F1 still remains low (about0.75% and1.05%, respectively).
Geometry-derived junction F1 must not be presented as direct neural
junction-head detection quality. These limitations are not hidden or repaired
by retuning thresholds on the benchmark.

See results.json and sparse_results.json for every case, metrics, paired
differences and descriptive bootstrap intervals. One seed and a small cohort
do not establish population-level superiority. The HAWP sparse addendum and
native-grid confidence audit were added after the primary dense-head evaluation;
they are exploratory checks, not preregistered primary evidence.

## Run the actual compact models on a new scan

Prepare Python3.10 and the official base checkpoints once, as documented in
[the existing environment guide](../adaptation_v2/RUNNING.md). The public
requirements and upstream source/weight download scripts are unchanged:

~~~sh
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
~~~

The browser report does not require these steps. For optional Python inference:

~~~sh
python -m floorplan_backend.single_model_ablation.portable \
  --arm cnn_only --image ../my_floorplan.png --output ../cnn_prediction.npz --device cuda
python -m floorplan_backend.single_model_ablation.portable \
  --arm hawp_only --image ../my_floorplan.png --output ../hawp_prediction.npz --device cuda
~~~

Outputs stay under the isolated parent workspace. The HAWP output has no
semantic wall-area mask. Each single-model path loads only its own base model.
The CNN path uses the preserved four rotations; HAWP uses the preserved512
grayscale preprocessing. No checkpoint is downloaded during inference.

Prefer assets/single_model_ablation/*_lossless.npz via portable.py. These use
FP64 differences to reconstruct the selected FP32 native weights bit for bit.
A measured one-ULP FP32-offset roundoff was amplified by CUDA TF32 convolution
(max HAWP logit difference0.00253 in one smoke case;1.9e-6 with TF32 disabled).
Original FP32 archives are preserved for provenance. Lossless archives avoid
that reconstruction error without retraining or changing learned values.

Selected checkpoint SHA256s, parameter deltas and compact archive hashes are
in selection.json and assets/single_model_ablation/lossless_manifest.json.
Public archives contain learned-head differences/fusion weights, not both
official backbone files. Existing source/weight and dataset licenses apply;
see ../../THIRD_PARTY_NOTICES.md.

## Reproduce training in a fresh isolated checkout

Do not overwrite completed runs. Use a new child checkout below AIDC; its parent
holds data, feature caches, full checkpoints and logs. The actual workspace is
/home/work/AIDC/RoomPlanner_Gate_20261207/TermProj_infgi.

On a NEW checkout only, archive the recorded results before generating new ones:

~~~sh
mkdir -p ../recorded_single_model/study
cp -a docs/single_model_ablation/. ../recorded_single_model/study/
mv assets/single_model_ablation ../recorded_single_model/weights
mv docs/single_model_ablation/selection.json ../recorded_single_model/selection.json
mv docs/single_model_ablation/sparse_protocol.json ../recorded_single_model/sparse_protocol.json
~~~

Keep the committed protocol, original v1/v2 studies and their compact weights.
Then run after preparing the existing dependencies/base checkpoints:

~~~sh
python -m floorplan_backend.adaptation_v2.restore
python -m floorplan_backend.adaptation_v2.features --partition development
python -m pytest -q tests/test_single_model_ablation.py
python -m floorplan_backend.single_model_ablation.study prepare
python -m floorplan_backend.single_model_ablation.study train --arm cnn_only
python -m floorplan_backend.single_model_ablation.study train --arm hawp_only
python -m floorplan_backend.single_model_ablation.study train --arm fusion
python -c "from floorplan_backend.single_model_ablation.study import export_and_freeze; export_and_freeze('cuda')"
python -m floorplan_backend.adaptation_v2.features --partition test
python -m floorplan_backend.adaptation_v2.diagnose
python -m floorplan_backend.single_model_ablation.study evaluate
python -m floorplan_backend.single_model_ablation.lossless
python -m floorplan_backend.single_model_ablation.sparse
python scripts/verify_single_model_runtime.py
python -m floorplan_backend.single_model_ablation.report
python -m pytest -q
node scripts/verify_ablation_report.cjs
~~~

The diagnostic command prepares the original3 frozen feature caches; it does not
change v2 selection. prepare verifies the recorded source/weight/cohort bindings.
Training refuses an existing run directory. Floating-point training is not
guaranteed bitwise identical across CUDA/runtime versions; exact compact-state
restoration is separately checked.

The actual run passed289 Python tests with6 skips before the lossless-format
addition. Additional final checks and browser observations are recorded in
validation.json/browser_validation.json. runtime_validation.json records6
fresh single-encoder inference cases (2 models ×3 original scans), compared
against the frozen feature cache and actual selected checkpoints.

The report is English under the course submission requirements. No presentation
slides or private model explanation files were generated or committed.
