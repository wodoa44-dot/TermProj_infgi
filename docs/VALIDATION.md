# Validation record

Verified on December 1, 2026, using Python 3.12.14 on Linux and CPU-only PyTorch 2.5.1. No GPU or hosted model API was used. Results below are observed checks, not target metrics.

## Integration tests

Command: `python -m pytest -q tests/test_api.py`

Observed result: **10 passed in 7.96 seconds**, with no skipped tests. The environment emitted one upstream Starlette warning about future `httpx` test-client compatibility; it did not prevent any test.

The checks exercised:

- Empty and corrupt uploads return 400 with a corrective error.
- An upload larger than 12 MiB returns 413.
- Candidate counts outside 1–50 return 422.
- Missing dog model/gallery assets return 503 and the complete preparation command, without fabricated candidates.
- A real uploaded held-out dog query returns the same 20 genuine candidates as the measured static manifest.
- Uploading an exact gallery photograph under a different filename excludes its pixel-identical self match.
- A real floorplan upload executes the official checkpoint and returns bounded room/wall/door/window/fixture geometry in original-image pixels, including interior holes and without guessed physical scale.
- All referenced demo images and semantic masks exist, and the HTML route responds successfully.

When running these tests on a fresh clone without prepared assets, model-dependent tests skip explicitly. Run `python scripts/prepare_all.py` first to reproduce the complete test run.

## Browser workflow inspection

The local app was opened through the managed preview server and inspected in Chrome. Both interfaces rendered with their real dataset images and labeled precomputed predictions.

Observed workflows:

1. The dog page initially showed five candidates and a caption identifying 20 available cached candidates.
2. Selecting Top 20 displayed all 20 genuine results.
3. Opening a candidate displayed the reference and candidate side by side, with a cosine score.
4. Saving the candidate updated the shortlist count and showed the stored candidate in the shortlist panel.
5. The room planner initially disabled furniture insertion until a two-point reference length was applied.
6. Applying a test reference enabled the furniture palette. A sofa could be added and rotated by 90 degrees.
7. Placing the sofa inside an available region showed no overlaps. Dragging it onto a detected wall produced a wall warning and a detected-room-boundary warning.
8. Saving and loading the layout restored the original sofa placement and cleared the collision warnings.

The test calibration was an interaction test, not an assertion about the building's true dimensions. The application requires a user's known real distance for meaningful measurements.

The first browser-tab creation stalled; a new tab in the same browser subsequently opened the preview and all listed workflow checks completed. No UI result was inferred from the stalled request.

## Frontend geometry checks

Commands:

```bash
node --check dist/app.js
node tests/test_geometry.cjs
```

Both passed. The geometry checks exercise rotated furniture footprints, wall contours with interior holes, wall/door intersections, furniture overlap, and containment. These are geometry correctness checks, not model-accuracy measurements.

## Model evaluation evidence

| Evaluation | Selection and measured result | Evidence |
|---|---|---|
| Dog retrieval | 80 queries and 226 gallery photographs from 80 published test identities; seed 2026. Recall@1 70/80; Recall@5 78/80. | [Evaluation JSON](../dist/data/dog_evaluation.json), [provenance](../dog_backend/PROVENANCE.md). |
| Room segmentation | First three official test images. Aggregate room mIoU 0.643776; pixel accuracy 0.880643. | [Evaluation JSON](../dist/data/floorplan_evaluation.json). |
| Icon segmentation | Same three images. Aggregate icon mIoU 0.604834; door IoU 0.625563. | [Evaluation JSON](../dist/data/floorplan_evaluation.json). |

Dog queries and gallery images have disjoint decoded-pixel hashes. Each query has a matching identity in the gallery; unknown-dog rejection is not measured. The displayed sample prefix is not selected by successful retrieval.

Floorplan scores compare raw semantic masks with the original SVG ground truth. They do not score contour simplification, physical scale, furniture optimization, or building safety. Aggregate mIoU is calculated after summing the per-image confusion matrices and is not the average of the three individual mIoUs.

## Reproduction boundaries

- The public repository includes source, pinned dependency requirements, attributed model/data downloaders, small result manifests, and evaluation records.
- Large pretrained files, original archives, local indexes, and copied dataset images are generated locally. Model weights were actually downloaded and loaded in the verified run.
- The private hosted preview serves real cached predictions and the client-side editor. Uploaded-image inference requires the local Python backend.
- The complete workflow was verified on Linux CPU. Other operating systems and hardware have not been separately tested.
- No benchmark score, production readiness, new model training, VLM execution, human team contribution, or presentation generation is implied by this record.
