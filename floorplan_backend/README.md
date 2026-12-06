# CubiCasa5K floorplan backend

This backend runs the authors' **pretrained hourglass convolutional network** on a real floorplan image. It exports semantic room, wall, door, window, and fixture regions in image pixel coordinates. The historical baseline and recognition experiments all use the same official checkpoint and original SVG ground truth; their separate decoding methods and evaluation subsets are identified explicitly.

The model is a CNN segmentation model, not a language model. Furniture placement and collision checks belong to the application that consumes these predictions; the checkpoint does not predict furniture layouts or their quality.

The original `inference.py` entry point remains unchanged. The application uses
`recognition_service.analyze_current_floorplan`, which validates the closed
evidence chain before enabling a four-view Wall consensus and fixed Door score
adjustment. A missing, rejected or stale profile retains the baseline. Both
earlier rejected experiments are preserved in the
[score-adjustment report](../docs/RECOGNITION_IMPROVEMENT.md) and
[rotation report](../docs/ROTATION_IMPROVEMENT.md). The
[conservative experiment](../docs/CONSERVATIVE_IMPROVEMENT.md) distinguishes
reused development measurements from its fresh paired test and actual timing.
This changes inference; it does not train or fine-tune the checkpoint.
The accepted application's contour exports additionally pass through
`geometry_cleanup.py`. It preserves semantic masks/metrics, retains polygon
parts and holes, and records repaired/split contours separately. Repaired parts
retain original-region score provenance instead of inventing new per-part scores.

## Official sources and attribution

- Source repository: [CubiCasa/CubiCasa5k](https://github.com/CubiCasa/CubiCasa5k).
- Source commit: `c34440266665a11f4484eb06cd2e4b7d72ad76c1`.
- Dataset: [CubiCasa5K on Zenodo, record 2613548](https://zenodo.org/records/2613548).
- Checkpoint: `model_best_val_loss_var.pkl`, linked by the upstream repository and downloaded from the authors' Google Drive link.
- Verified checkpoint SHA-256: `dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`.

The official dataset record declares **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). The [Zenodo API metadata](https://zenodo.org/api/records/2613548), checked on December 1, 2026, identifies `metadata.license.id` as `cc-by-nc-sa-4.0`. The vendored upstream repository source has a separate **Creative Commons Attribution-NonCommercial 4.0 International** declaration in its unmodified [LICENSE](vendor/CubiCasa5k/LICENSE). Preserve the applicable dataset or source attribution and license; the repository's license does not replace the dataset record's ShareAlike condition. See [the project notices](../THIRD_PARTY_NOTICES.md) for the complete attribution and source/data distinction.

`provenance.json` records actual source URLs, source hashes, dataset archive members, sample hashes, and checkpoint information. The 208,651,193-byte checkpoint is downloaded locally and should not be committed to Git.

## Reproduce the demonstration

Run these commands from the repository root after installing its Python requirements. A CPU-only PyTorch installation is sufficient.

```bash
python -m floorplan_backend.download_assets --samples 3
python -m floorplan_backend.build_demo --max-side 768
```

The downloader retrieves the pinned upstream Python source, the official checkpoint, and the first three entries of the official 400-image test split. It uses HTTP byte ranges to extract just the selected PNG images and SVG annotations from the official 5.47 GB ZIP archive. The original demonstration transferred approximately 4.10 MB from that archive, in addition to the checkpoint. If the dataset host stops supporting byte-range requests, the script fails explicitly instead of silently downloading the full archive.

The tested Python environment uses PyTorch 2.5.1+cpu, NumPy 1.26.4, Pillow 11.3.0, SciPy 1.15.3, scikit-image 0.25.2, OpenCV 4.11.0.86, Shapely 2.2.0, svgpathtools 1.8.0, and lmdb 1.8.1. The annotation parser is needed for evaluation, while inference uses the model source, PyTorch, NumPy, Pillow, and OpenCV.

### Run an uploaded image

```bash
python -m floorplan_backend.inference path/to/floorplan.png \
  --output output/floorplan.json --max-side 768 --device cpu
```

The public Python entry point is:

```python
from floorplan_backend.inference import analyze_floorplan

result = analyze_floorplan(
    "path/to/floorplan.png",
    max_side=768,
    device="cpu",
    sample_id="uploaded",
    image_url="/uploads/floorplan.png",
)
# result contains {"model": {...}, "sample": {...}}.
```

The model is cached within the process. The caller supplies an image URL when the frontend needs to display the uploaded image. A missing checkpoint raises a clear error asking for asset download.

## Inference pipeline and model analysis

1. Read the image, apply its EXIF orientation, and convert it to RGB.
2. Bound the input's longest side to 768 pixels by default. Convert the RGB array to a `[1, 3, H, W]` float tensor and normalize its values to `[-1, 1]`, matching the original model's input convention.
3. Construct the exact upstream `hg_furukawa_original` architecture with 44 output channels. Load the complete `model_state` with `strict=True`. The original training initializer is unnecessary because the provided checkpoint already contains every model parameter.
4. Run inference with gradients disabled. Split the output into 21 junction heatmaps, 12 room logits, and 11 icon logits. The current export uses the room and icon channels; it does not consume the junction heatmaps.
5. Bilinearly resize the semantic logits to the original image resolution, then apply softmax and take the most likely class at each pixel.
6. Extract connected semantic contours, simplify them, retain interior holes, and discard very small components. This is an explicit contour exporter, rather than the authors' complete junction-based polygon postprocessing pipeline.

The room labels are Background, Outdoor, Wall, Kitchen, Living room, Bedroom, Bathroom, Hallway, Railing, Storage, Garage, and Other room. Icon labels are Empty, Window, Door, Closet, Electrical appliance, Toilet, Sink, Sauna bench, Fireplace, Bathtub, and Chimney. Railings are included in the exported wall-obstacle group.

## Frontend contract

`artifacts/floorplan.json` contains one model record and a list of sample records. A live inference request returns the same sample shape under a singular `sample` key.

```json
{
  "model": {"name": "CubiCasa5K pretrained hourglass", "status": "precomputed"},
  "samples": [{
    "id": "cubicasa_01",
    "name": "CubiCasa test floorplan 01",
    "image": "/data/floorplan/cubicasa_01.png",
    "imageSize": {"width": 2319, "height": 1555},
    "rooms": [{"id": "room-1", "name": "Kitchen", "polygon": [[0, 0], [1, 0], [1, 1]], "holes": []}],
    "walls": [],
    "doors": [],
    "windows": [],
    "fixtures": []
  }]
}
```

The tiny triangle above illustrates the schema only; actual predictions are in the generated JSON. Every exported vertex uses original-image pixels, with the origin at the top left. `holes` contains interior contour rings, which consumers should respect for rendering and collision checks. In the original baseline, `areaPixels` is the OpenCV exterior-contour area and does not subtract holes. Cleaned exports recompute exterior-ring area and add hole-subtracted `netAreaPixels`. `meanModelProbability` is an original-region mean softmax value, not calibrated geometric reliability. Repaired/clipped parts use `sourceMeanModelProbability` with an explicit original-region scope because no per-part confidence was recomputed.

No physical scale is inferred. Require the user to calibrate a known distance before converting furniture dimensions from meters to pixels. The frontend should preserve the input image's aspect ratio and scale coordinates together with the displayed image.

## Generated artifacts

- `floorplan.json`: model metadata and all sample polygons for the static frontend.
- `evaluation.json`: per-sample and aggregate confusion matrices, class IoUs, mean IoUs, pixel accuracies, and measured inference timings.
- `provenance.json`: the exact model/data acquisition record.
- `<sample>.png`: the actual original floorplan image.
- `<sample>.json`: the corresponding predicted sample record.
- `<sample>_rooms.png` and `<sample>_icons.png`: predicted raw class-index masks.
- `<sample>_gt_rooms.png` and `<sample>_gt_icons.png`: class-index masks rasterized from the true SVG annotations.
- `<sample>_overlay.png`: a visual inspection image of predicted room and door contours.

The default asset URL prefix is `/data/floorplan`. Copy the artifact files to that static path, or set `--asset-base` when building them. The raw class masks contain low integer class values, so they will appear mostly dark without a visualization palette.

## Measured demonstration results

These results were actually produced on December 1, 2026, on CPU with four PyTorch threads and a maximum input side of 768 pixels. The three images are a fixed prefix of the official test split; they were not selected for high scores.

| Sample | Official test folder | Room mIoU | Icon mIoU | Inference time |
|---|---|---:|---:|---:|
| cubicasa_01 | high_quality_architectural/1191 | 0.667886 | 0.681715 | 1.174 s |
| cubicasa_02 | high_quality_architectural/2536 | 0.686881 | 0.626542 | 1.724 s |
| cubicasa_03 | high_quality_architectural/2530 | 0.682655 | 0.523292 | 1.283 s |

Aggregating the confusion matrices across all three images gives **room mIoU 0.643776** and **icon mIoU 0.604834**. Room pixel accuracy is 0.880643; icon pixel accuracy is 0.969955. The aggregate door-class IoU is 0.625563. Icon pixel accuracy is influenced heavily by the empty background, so per-class IoU is more informative about individual objects.

For each semantic class, IoU is the intersection divided by the union of predicted and true class pixels. Mean IoU averages over classes with a nonempty union, including classes predicted incorrectly when no true instance is present. Aggregate mIoU is computed from the summed confusion matrices, not by averaging the three per-image mIoUs. The JSON also reports mean IoU excluding background and all per-class values. A class absent from both prediction and ground truth has a null IoU.

Timing includes the network forward pass, full-resolution interpolation, softmax, and class selection; it excludes image loading, model loading, contour extraction, SVG parsing, and file export. The first model load took 0.764 seconds in this run, with later calls using the process cache. Timings will vary across machines and inputs.

This is a **three-image demonstration evaluation**, not a reproduction of the full 400-image benchmark. It uses bounded-resolution inputs and no rotation ensemble, and therefore should not be presented as the paper's benchmark result. Polygon extraction can split one architectural room into multiple semantic components, miss thin walls or doors, and inherit segmentation errors. The app should expose the overlay for review before using these regions for furniture placement.
