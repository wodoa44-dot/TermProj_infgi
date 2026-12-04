# Room Planner model analysis

The executed neural model is the official CubiCasa5K pretrained hourglass CNN
(`hg_furukawa_original`), not a language model. Its source is pinned to
`c34440266665a11f4484eb06cd2e4b7d72ad76c1`; the checkpoint SHA is in the backend
README and provenance. No training or fine-tuning is performed.

## Input and inference

`floorplan_backend/inference.py:predict_masks` decodes RGB, normalizes EXIF
orientation, bounds the longest side to 768 px by default, and constructs a
`[1, 3, H, W]` float tensor normalized as `2 * pixels / 255 - 1`.
`load_model` instantiates the original source architecture, strictly loads
the complete official state dictionary, enters evaluation mode and runs
under `torch.inference_mode()` on CPU. Missing weights fail explicitly.

## Output and postprocessing

The network emits 44 channels: 21 junction heatmaps, 12 room classes and
11 icon classes. Room/icon logits are bilinearly resized to original image
dimensions before softmax/argmax. Semantic masks retain original pixel
coordinates. Contours preserve interior holes; simplified polygons describe
rooms, walls, doors, windows and fixed fixtures. Junction channels are not
used to claim a new vector-reconstruction model.

## Application pipeline

The HTML distinguishes precomputed sample predictions from successful live
API inference. User calibration converts furniture meters into pixels.
Rotated footprints and exact polygon unions enforce geometric constraints;
seeded multi-start search and grid BFS generate and score layouts. These
operations consume model predictions but are not learned neural outputs.
The English requirements parser is explicit grammar, not a VLM/LLM.

## Evaluation and limits

The first three original official test SVGs provide pixel-level ground truth.
Metrics use aggregate confusion matrices, not a mean of per-image mIoUs.
Room mIoU: 0.643775; icon mIoU: 0.604836; door IoU: 0.625563. This is a fixed
small demonstration subset, not the full test benchmark. Simplified UI
polygons are not substituted for the raw masks in accuracy calculations.
No physical scale is inferred. Walls/doors can be missed, so corrections,
measurements and door-swing clearance remain necessary.
