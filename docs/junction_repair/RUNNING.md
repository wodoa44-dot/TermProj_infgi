# Junction supervision and final-line repair

Open [JunctionRepair.html](https://wodoa44-dot.github.io/TermProj_infgi/JunctionRepair.html).
The single English HTML embeds 23 scans, 10 visual arms, all 16 measured arms,
native probability maps, the proposal head used by inference, original truth, learning curves and
paired uncertainty. Save it to use offline. No account, runtime network request
or separate weight download is required for this measured report.
It is precomputed evidence; it does not perform PyTorch inference in a browser.

All earlier planners, single-model comparisons, reports and checkpoints remain
unchanged. The default app is not replaced. No presentation slides or private
model-explanation files are included. This study concerns floorplan perception;
furniture search, room-use recommendation and door-detector training are unchanged.

## What the controlled diagnosis established

Only the same 64 training and 16 validation scans informed diagnosis/selection.
On validation16, replacing the old trained dense line decoder alone leaves
every full sparse HAWP output bitwise unchanged. Replacing only the trained
junction head reproduces all changes. Hooks observe zero calls to the dense
decoder in the HAT/offset/EPD LOIAlign/MLP path.

All 80 Gaussian targets already contain exact unit centers. Missing positive
centers are not the cause. Old HAWP mean probability at truth points improves
0.078→0.185 while recall above 0.5 falls 5.65%→0.41%; a smaller scalar loss is
not proof of successful peak detection. The original structural checkpoint
criterion ignored direct neural point quality. Numerical sigmoid clamping
blocks gradients on extreme mistakes, but affects few development positives;
the stable-only control shows it is not the dominant explanation.

See diagnosis.json for actual swaps, probability/loss statistics and gradients.
Geometric skeleton junctions and neural junction-head detections are separate
targets and must not be reported as one metric.

## Controlled repair and frozen decisions

Every native arm starts independently from official pretrained heads.
The encoders, HAT/offset heads, EPD LOIAlign and final verification MLP stay frozen.
Trainable parameters: CNN output heads 42,328; HAWP dense line/final binary
junction heads 775,332; fusion Gate 16,598.

Four HAWP arms: legacy focal, stable log-sigmoid focal, positive term ×8,
and positive ×8 plus confidence-gated frozen-teacher retention (weight 0.05,
teacher confidence ≥0.7). Three fusion arms omit the numerical-only condition.
Same 64 train/16 validation identities, seed 2039, minibatch order, FP32,
batch 1, eight native/joint epochs, AdamW, native LR 2e-5, weight decay 1e-4,
gradient clip 5. Fusion adds the same 12 Gate-warmup epochs and Gate learning
rates as before. Runtime math settings and actual gradients/deltas are recorded.

The new legacy controls use the same point-aware checkpoint criteria as repair
arms. Old epoch-8 HAWP and every previous model remain separate controls.
Do not attribute the entire historical-to-new gain to the new loss.
Validation selects hawp_retained epoch 2 and fusion_retained joint epoch 3.
The positive-only HAWP has better test point F1, but was not chosen after test.

For the separately evaluated integrated HAWP, the dense head comes from the
same retained run's original dense-validation-selected epoch 8. The junction
head remains epoch 2. This task-head combination and both checkpoint hashes
were frozen before benchmark inference; no extra training or model capacity.

The identical validation-only decoder search is applied to both old adapted
HAWP and repaired HAWP. Both choose junction alpha 0, support exponent 2,
radius 2 at 512 resolution, 32 samples per line. Therefore actual final sparse
proposals use the ORIGINAL official junction head. The repaired learned
junction head is improved but auxiliary in this final path.

The final MLP score is multiplied by learned dense line support squared.
The original 0.05 verified-line threshold is unchanged. This filters poorly
supported verified lines; it does not create new proposals or train the MLP.
Alpha 0 exactly preserves the official proposal head; exponent 0 exactly
preserves the old verifier scores. The old-integrated control shows that
connecting existing line evidence explains most final-line recovery.

## Actual same-cohort results

Mean per-image values; final verified/graph output, except explicitly noted.
Point F1 is native-grid NMS at fixed 0.5, then normalized 128-coordinate
one-to-one matching within 1% diagonal. The old 128-resampled point metric
is retained separately. Centerline/skeleton metrics use the unchanged scorer.

| Fixed reused test20 | Centerline F1 | Skeleton junction F1 | Direct learned-head F1 | Final Wall IoU |
| --- | ---: | ---: | ---: | ---: |
| HAWP official | 60.58% | 12.47% | 24.36% | N/A |
| Previous trained HAWP, epoch 8 | 57.09% | 8.24% | 2.43% | N/A |
| Matched legacy HAWP, point-aware selection | 60.85% | 12.05% | 18.13% | N/A |
| Stable-only HAWP | 60.86% | 12.05% | 18.10% | N/A |
| Positive ×8 HAWP | 56.85% | 8.37% | 35.04% | N/A |
| Retained HAWP, before integration | 59.94% | 11.27% | 27.71% | N/A |
| Previous trained HAWP + integration | 65.99% | 19.92% | 2.43% | N/A |
| Repaired HAWP + integration | 66.64% | 19.46% | 27.71% | N/A |
| Preserved pretrained system | 95.04% | 38.65% | 68.26% | 75.62% |
| Preserved current v2 fusion | 95.78% | 38.63% | 0.75% | 76.15% |
| Matched legacy fusion | 95.74% | 38.61% | 7.67% | 75.84% |
| Positive ×8 fusion | 95.74% | 38.26% | 56.68% | 76.00% |
| Retained fusion | 95.39% | 38.16% | 61.41% | 75.90% |

Do not confuse the integrated HAWP's repaired auxiliary head F1 with the
official proposal head used by final inference (24.36% on test20).
The proposal-head view shows this actual head's probability map with common
0.5/NMS3 evaluation points, not HAWP's internal top-k/offset-refined candidates.
HAWP predicts line pixels, not wall areas; its Wall IoU is unsupported.
Raw fusion Wall IoU is on the work grid, final Wall IoU on original masks:
compare models WITHIN the same stage.

On original3, previous HAWP→repaired integrated centerline is 55.99%→69.81%;
direct learned head 1.21%→31.41%. Old-integrated HAWP is higher on these
three (70.65% centerline /25.12% skeleton junction) than repaired integrated
(69.81%/23.54%). Retained fusion point F1 is 72.51%, while final Wall IoU
changes 76.76%→76.81%. These original scans were already observed.

Repaired integrated vs previous trained HAWP improves centerline on 19/20
and loses on 1/20, mean +9.55 pp, descriptive paired-bootstrap 95% interval
[+5.65,+13.75] pp. Against equally integrated old weights, centerline gains
only +0.65 pp and skeleton junction falls -0.47 pp. Fusion native point F1
gains +60.67 pp over v2, but centerline falls -0.39 pp and Wall IoU -0.25 pp.
The repaired fusion direct head remains below the pretrained system's 68.26%.
There is no universal superiority claim and no default-model promotion.

## Sources, data and weights

- [CubiCasa5K source](https://github.com/CubiCasa/CubiCasa5k/tree/c34440266665a11f4484eb06cd2e4b7d72ad76c1),
  pinned c34440266665a11f4484eb06cd2e4b7d72ad76c1.
- [Official CNN checkpoint](https://drive.google.com/uc?export=download&id=1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK),
  SHA256 dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2.
- [HAWP source](https://github.com/cherubicXN/hawp/tree/92ae446875ef9296fc95de7313519aabd638ebb5),
  pinned 92ae446875ef9296fc95de7313519aabd638ebb5.
- [Author-published HAWPv3 checkpoint](https://github.com/cherubicXN/hawp-torchhub/releases/download/HAWPv3/hawpv3-imagenet-03a84.pth),
  SHA256 b722673e5f8de6b8a5fc44b560a96f97cafa367f8958f436d2e93c74f0619dc1.
- [Original floorplans and SVG labels](https://doi.org/10.5281/zenodo.2613548).
  The prior HF SKv4 release supplies the fixed identities; this study uses
  restored ORIGINAL PNG/SVG-derived native labels, not the resized SKv4 masks.
  The immutable 64/16/20 manifest is ../adaptation_v2/manifest.json.
- demo_truth_manifest.json records original3 official members, CRCs, SHA256s
  and 54/24/39 SVG points. Official scan pixels and regenerated room/icon masks
  match the existing images/truth exactly. No diagnostic image enters training.
- ../../assets/junction_repair contains seven learned head/Gate archives
  and one mixed-head archive. FP64 offsets reconstruct FP32 tensors exactly.
  Large official base checkpoints are developer setup, not embedded in HTML.
  Existing source/checkpoint/dataset conditions and attribution remain in
  ../../THIRD_PARTY_NOTICES.md. Dataset adaptations retain CC BY-NC-SA 4.0.

## Fresh inference without private training checkpoints

Use Python 3.10; the measured runtime is torch 2.5.1+cu121 on a CUDA GPU.
Use the existing environment requirements and explicit one-time setup:

~~~sh
python -m pip install -r requirements-gate-gpu.txt
python scripts/prepare_inference.py
python scripts/prepare_structure_assets.py
python -m floorplan_backend.junction_repair.predict \
  --arm hawp_integrated --image ../my_floorplan.png \
  --output ../private/my_new_prediction.npz --device cuda
~~~

Also supported: --arm hawp_retained (new direct head, original sparse path)
and --arm fusion_retained (fresh CNN+HAWP features and unchanged graph decoder).
Use --device cpu for CPU inference; CPU latency is not benchmarked here.
Output must stay below the isolated checkout's parent, and existing output
files are rejected. No model download occurs during inference. The NPZ
contains raw/final masks, learned and actual proposal probabilities, and
verified/rescored lines for HAWP. The browser report needs none of this setup.

## Full GPU rerun in a NEW child checkout under AIDC

Keep the current workspace and its completed runs. In a fresh checkout, its
parent holds data, feature caches and private full checkpoints. A clean
installation/full rerun on a second device has not been performed.

Archive the checked-in repair outputs; keep protocol.json and all OLD studies
and their compact assets intact. The frozen protocol checks 101 historical files.

~~~sh
mkdir -p ../recorded_junction_repair
cp -a docs/junction_repair ../recorded_junction_repair/study
mv assets/junction_repair ../recorded_junction_repair/weights
mv docs/junction_repair/selection.json ../recorded_junction_repair/selection.json
mv docs/junction_repair/model_selection.json ../recorded_junction_repair/model_selection.json
mv docs/junction_repair/integration_protocol.json ../recorded_junction_repair/integration_protocol.json
python -m floorplan_backend.adaptation_v2.restore
python -m floorplan_backend.adaptation_v2.features --partition development
python -m floorplan_backend.junction_repair.study prepare
python -m floorplan_backend.junction_repair.study train --family hawp --condition legacy
python -m floorplan_backend.junction_repair.study train --family hawp --condition stable
python -m floorplan_backend.junction_repair.study train --family hawp --condition balanced
python -m floorplan_backend.junction_repair.study train --family hawp --condition retained
python -m floorplan_backend.junction_repair.study train --family fusion --condition legacy
python -m floorplan_backend.junction_repair.study train --family fusion --condition balanced
python -m floorplan_backend.junction_repair.study train --family fusion --condition retained
python -m floorplan_backend.junction_repair.select
python -m floorplan_backend.adaptation_v2.features --partition test
python -m floorplan_backend.adaptation_v2.diagnose
python -m floorplan_backend.junction_repair.demo_truth
python -m floorplan_backend.junction_repair.evaluate
python -m scripts.verify_junction_repair_runtime
python -m floorplan_backend.junction_repair.report
python -m scripts.verify_junction_repair_assets
npm ci
node scripts/verify_junction_repair_report.cjs
python -m pytest -q
npm test
~~~

Training refuses an existing run directory. Selection refuses an existing
integration protocol. CUDA training is not promised bitwise identical on
another machine; selected public checkpoint restoration IS checked exactly.
Original3 diagnose re-creates its frozen input features using existing public
models; it does not select a new model. The private epoch checkpoints are only
needed for training provenance verification, not public image inference.

Actual validation: 307 Python tests passed, 6 skipped; 16 existing JavaScript
tests passed. Eight public states restore exactly; nine fresh model/image
paths on original3 match cached probabilities and structural pixels exactly.
All 184 final fusion opening checks pass. The report's 920 embedded overlays
match measured arrays, and its displayed metrics match evaluation JSON.
The 138 cohort/case/stage/view checks use JSDOM with explicit image/canvas
mocks; that is a DOM contract check, not visual browser evidence.
Public browser observations are recorded separately in browser_validation.json.

## Remaining limits

One seed, small training cohort, reused test20, already-observed original3.
No test-driven checkpoint or threshold changes in this study; it is still
not a newly unseen confirmation set. Bootstrap intervals describe only these
paired cases. Stronger auxiliary peaks need not improve the final proposal
graph, and integration can help old weights as well. No room-text model,
full-backbone fine-tuning, trainable final verifier, or new furniture benchmark
was introduced. Default planners remain unchanged.
