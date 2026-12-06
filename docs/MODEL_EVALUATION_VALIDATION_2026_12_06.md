# Model analysis and expanded evaluation validation, December 6, 2026

## Actual model execution

The unchanged official CubiCasa checkpoint was verified by SHA256 and loaded
strictly from the pinned source. One existing real input was inspected with
27 salient module hooks: 17,354,456 parameters, input `[1,3,515,768]`, raw output
`[1,44,516,768]`. Three uninstrumented repeats produced identical masks.
The original demonstration files, weights and three-image metrics are retained.

Expanded evaluation performed 60 predictions on 40 distinct new official
images: validation 20 at 768 and 1024, followed by a separate test 20 at the
development-selected 768 setting. Actual masks were compared with the authors'
original SVG rasterizer. No mock prediction is included in those reports.

See [the full method and measured results](MODEL_EVALUATION.md) and
[the independent review](EVALUATION_PROTOCOL_REVIEW.md). Pixel IoU is separate
from geometry/furniture feasibility and does not establish physical dimensions.
No training, fine-tuning, browser model inference or full-benchmark reproduction
is claimed. These category-balanced small subsets do not establish performance
on Korean apartment plans.

## Automated checks

The full local Python suite finished with **55 passed, zero skipped**. Of these,
51 are committed application/evaluation checks; four are preexisting local
contribution-helper tests outside this increment. One existing Starlette
TestClient deprecation warning was emitted.

New evaluation checks cover 24 runner/metric scenarios, five predeclared
selection-policy scenarios and nine independent protocol/metric checks. The
independent checks verify all 80 acquired file hashes, official membership,
partition disjointness, exclusion of the original three test images, all
reported per-image/per-class and pooled matrices/ratios, and the frozen
development-to-holdout evidence chain. Synthetic/mock unit fixtures are
explicitly labeled; they are not the 60 actual evaluation predictions.

```bash
python -m pytest -q
python -m pytest -q tests/test_model_evaluation.py tests/test_evaluation_selection.py tests/test_evaluation_protocol.py
```

Python syntax and the generated HTML's JavaScript syntax were checked.
Tracked evaluation JSON is pinned to LF for exact frozen hashes. Source hashes
record the actual run's raw bytes; several original Python files used CRLF.
Git stores their LF equivalent. The [source portability map](model_evaluation/source_portability.json)
records both raw and canonical LF hashes. `python scripts/verify_model_evidence.py`
accepts Python LF/CRLF equivalence and rejects changed code; it also verifies
exact frozen JSON and HTML hashes. No frozen measurement was rewritten.
The original PNG/SVG evaluation data and full-size
masks remain under the ignored developer data directory and are reproducible
with the checked-in acquisition script and manifest.

## Browser and standalone report

`ModelAnalysis.html` was opened in the in-app browser from a local HTTP server.
All six stages displayed their recorded data. Verified interactions included:

- Normalization slider: 255 becomes 1.0000.
- Module selection: the recorded deepest residual tensor is `[1,512,8,12]`.
- Comparison selection: the actual `dev_10` image loads at 1440 x 900, with
  original, prediction, SVG truth and disagreement panels.
- Measured-scale illustration: 300 px / 6 m gives 50 px/m and a 1.2 m desk
  becomes 60 px; the illustration is clearly separate from sample dimensions.
- Evaluation selection: the 1024 development Bathtub row displays IoU zero,
  recall undefined, zero true pixels and 225 predicted pixels.

The tested browser reported no console errors. A screenshot was inspected for
readability. The report embeds six actual comparison cases plus the inspection
image and existing geometry overlay, with no external script/style dependency.
It displays recorded inference and performs no live CNN execution or download.
Build bytes/hash and report bindings are recorded in
[analysis_build.json](model_evaluation/analysis_build.json).

No course presentation slides were generated. Code, comments, HTML and
documentation are English; the user-facing chat explains the work in Korean.
