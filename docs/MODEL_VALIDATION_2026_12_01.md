# CubiCasa model validation, December 1, 2026

The official checkpoint and first three official test image/SVG pairs were
downloaded and actually inferred on Windows CPU. Runtime: Python 3.14.2,
torch 2.11, NumPy 2.4, Pillow 12, OpenCV 5.1. Exact current pins are in
requirements-windows.txt; original Python 3.12 Linux pins remain separate.

Aggregate room mIoU 0.643775, icon mIoU 0.604836, door IoU 0.625563.
Approximately one-millionth differences from the initial Linux measurement
are numerical variation, not accuracy gains. Complete matrices and timing:
`dist/data/floorplan_evaluation.json`. Earlier floorplan measurements remain
in `docs/baseline_1724b88/floorplan_evaluation.json` and Git history.

The original architecture and weights are unchanged. Four explicit scalar
conversions in the original SVG parser support NumPy 2 and preserve rounded
annotation coordinates. Predicted masks, ground-truth masks, overlays and
original images are included in `dist/data/floorplan`.

Reproduce: `python scripts/prepare_all.py`, then inspect the measured JSON.
Source URLs, exact hashes and license scopes remain in backend provenance.
