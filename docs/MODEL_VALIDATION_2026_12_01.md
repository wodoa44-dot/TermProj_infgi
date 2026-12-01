# Fresh model validation on Windows, December 1, 2026

The original `1724b88` measurements remain available in Git. This is a fresh
run with the same original sources and fixed selection, not a reuse of the
previous report. CPU runtime: Python3.14.2, torch2.11.0+cpu, torchvision0.26.0,
NumPy2.4.0, Pillow12.0.0, OpenCV5.1.0.95. The existing Python3.12 Linux pins
remain a separate reproducible environment.

## Dog retrieval and alternative encoders

Official DogFaceNet CC BY4.0 aligned data and published held-out identities:
<https://zenodo.org/records/12578449>. Original seed2026,80 distinct identities,
226 gallery photos,80 queries. The same image selection is used by every
encoder below; no fine-tuning or successful-case selection.

| Encoder | Recall@1 | Recall@5 | Actual inference/preparation time |
|---|---:|---:|---:|
| Original ResNet18 ImageNetV1,512D |70/80=87.5%|78/80=97.5%|38.824s in comparison;114.330s original preparation including import/selection |
| MobileNetV3 Large ImageNetV2,960D |72/80=90%|80/80=100%|29.044s |
| COCO SSDLite dog crop + ResNet18 |70/80=87.5%|80/80=100%|294.665s including detection |
| Bundled browser MobileNetV1 alpha0.25,256D |57/80=71.25%|72/80=90%|97.218s over306 images, TensorFlow.js4.22 pureJS CPU in Node24 |

Times are from this machine and include different scopes as labeled; they are
not comparable serving latency claims. Browser WebGL latency will differ.

The detector found dogs in273/306 aligned face photos at score>=0.35. It is a
COCO **whole dog detector**, not a face detector or dog-identity network. The
33 misses retain their already aligned original image only in this controlled
dataset comparison. Field notices must review/select the dog crop or remain
unindexed; absence of a detection does not prove absence of a dog. Highest
score dog crops use8% padding, and multiple dogs require manual review.

MobileNetV3 improves this small closed-set retrieval subset. This is not evidence
of improved missing-dog field accuracy. The browser model gives lower measured
recall in exchange for small weights and direct private on-device inference.
The baseline is retained. No model scores are identity probabilities.

`dist/data/dog_model_comparison.json` includes every query's result and a
leave-identity-out unknown proxy. The first40 queries calibrate a95th-percentile
negative threshold, and the remaining40 evaluate it. Held-out unknown false
acceptance was0%,7.5%,0% for the three Python variants respectively, while
correct accepted known queries were42.5%,60%,27.5%. This narrow derived proxy is
not independent field unknown-dog validation and is not used as a guaranteed
automatic identity decision. Do not interpret the zero observed counts as a
zero-risk false-match guarantee.

## CubiCasa5K

Official checkpoint SHA256
`dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`
and the first3 entries of the400-image official test split were downloaded
again. The source architecture/checkpoint and max-side768 input are unchanged.
Original SVG annotations are parsed for pixel-level ground truth.

The vendored annotation parser has a documented NumPy2 compatibility change:
four assignments use `np.asarray(value).item()` to extract a1x1 matrix scalar.
This preserves the same rounded coordinate values and fixes NumPy2's rejection
of implicit matrix-to-scalar conversion. This change affects the annotation
parser only; no network layer or weight was changed.

Room aggregate mIoU is0.643775 (original Linux0.643776); the one-millionth
difference is a runtime numerical variation, not an accuracy gain. Complete
confusion matrices, icon metrics and per-sample timing are in
`dist/data/floorplan_evaluation.json`. Predicted masks, ground-truth masks,
overlays and original images are included in `dist/data/floorplan` so no user
preparation/download step is needed for these samples. Their upstream
CC BY-NC-SA4.0 dataset attribution and noncommercial restriction still apply.

## Reproduction

```text
python scripts/prepare_all.py
python -m dog_backend.compare --download
npm install --prefix .cache/browser-tools @tensorflow/tfjs@4.22.0 jpeg-js@0.4.4
python scripts/prepare_browser_assets.py
node scripts/evaluate_browser_dog.cjs
```

The browser model/runtime and real sample assets are checked in. These commands
are for developers reproducing measurements, not a prerequisite for users
opening the HTML. Python weights and archives remain excluded from Git.

Model sources and official weights:

- ResNet18: <https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.resnet18.html>
- MobileNetV3: <https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.mobilenet_v3_large.html>
- SSDLite: <https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html>
- Browser MobileNet model: <https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json>
- CubiCasa5K: <https://github.com/CubiCasa/CubiCasa5k>

Exact optional checkpoint SHA256 values are in
`dist/data/enhancement_weights.json`; browser source/runtime hashes and the
retained Apache2 license are in `dist/browser-model`. The upstream torchvision
source is BSD3-Clause. No independent license for torchvision weight contents
is inferred from that source-code license; Python checkpoint downloads remain
developer-controlled and outside the public repository.
