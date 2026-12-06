# Independent review: paired wall and door recognition experiment

This experiment keeps the official pretrained weights and the maximum input
side of 768 pixels fixed. It investigates class-logit decision offsets for
room-head Wall (class 2) and icon-head Door (class 2). The heads are different
classification tasks even though the target class IDs coincide.

Decision offsets trade precision and recall; they are not training or evidence
that the model's probabilities are statistically calibrated. Any improvement
claim requires the predeclared comparison on the new, untouched test subset.

## Decoder correctness

For a target logit `z_target`, define the margin against the best other class:
`margin = z_target - max(z_other)`. Adding a target bias changes only that
target's decision boundary. The winning other-class identity must also be
retained so a target pixel can correctly switch back to another class.

Exact ties need an explicit policy matching the baseline decoder: PyTorch's
first maximum wins, so lower class indices precede class 2 and higher indices
follow it. A blanket `margin + bias >= 0` rule incorrectly awards all ties to
the target. Cache precision must not silently change decisions near zero.

The application's original decoder uses `softmax(...).max(...)` on interpolated
logits. Finite-precision softmax can create probability ties from extremely
small logit differences. Thus zero-bias equivalence must compare actual masks
with this baseline decoder, not assume raw-logit argmax is always identical.
The experiment needs exact zero-bias mask equality, including tie and near-tie
fixtures, before treating the cached margin route as equivalent.

An independent FP32 check confirmed this risk: with all other logits at -100,
class 1 at 0 and target class 2 at `1e-8`, raw-logit argmax chooses class 2,
while the original softmax decoder chooses class 1 because both probabilities
round to 0.5. This is a numerical unit example, not a measured model-accuracy
result.

For nonzero offsets, the compact implementation uses explicit FP32
target-versus-best-other logit comparison and recalculates confidence values.
At extreme near-ties this can differ numerically from the original softmax
winner, including between non-target classes. Therefore only the zero-offset
path claims exact baseline equivalence; measured non-target budgets evaluate
the complete changed decoding behavior. Recalculated softmax confidence is
not a validated reliability estimate.

## Cache provenance and timing

Prediction caches deliberately contain no ground truth. Each binds to the
input image hash, official checkpoint hash, inference/refinement source
hashes, original dimensions, maximum input side, target/head class mapping
and array format. The evaluation manifest independently binds the SVG hash,
and report source hashes bind the ground-truth parser and scoring code.
Cache reuse after any relevant prediction input or implementation change
must fail explicitly.

Cached bias-grid evaluation is application postprocessing. Its runtime is
not neural inference time. Compare full baseline and refined inference under
the same resolution, hardware and timing scope, and report search/cache setup
time separately. Frozen weights alone do not establish matching preprocessing
or decoding, so source and zero-bias checks remain necessary.

## Development selection and fresh test separation

Use the existing 20 official-validation examples for all offset-grid search.
Freeze the grid, objective, precision floors, non-target quality budget and
selection decision before evaluating the new test set. A selected setting
must improve both target IoUs under the declared development conditions;
retaining the baseline is a valid outcome when no candidate qualifies.

The development-only manifest and a fresh-test ID/path plan are fixed before
the development result is selected. A later full manifest adds actual acquired
test image/SVG hashes without changing that preselected plan. Hashes bind the
development report and selection to the development manifest, protocol,
test plan and source versions; final paired results also bind the full manifest.

The new 20-image official-test set must exclude the original three demos,
the prior 20-image holdout and every earlier evaluation path. Selected image
hashes must be checked against available previously inspected image hashes.
Record every selected example and every failure rather than choosing images
after inspecting model results. Do not tune again using fresh test outcomes.

The official quality-folder balance intentionally differs from the natural
full-dataset proportions. These small selected subsets do not support a full
CubiCasa benchmark or a population-wide accuracy guarantee.

## Paired metrics and resampling

Run baseline and candidate on exactly the same test images and annotations.
Record each image's baseline metric, candidate metric and candidate-minus-
baseline delta. Wall and Door IoU/precision/recall/support must be reported
alongside non-target room/icon metrics and pixel counts.

For each bootstrap replicate, sample image indices once, then use those same
indices to aggregate baseline and candidate confusion matrices. Calculate
each metric on its pooled matrix and subtract candidate minus baseline.
Percentiles of those paired differences describe resampling variability.
Subtracting two independently calculated confidence intervals is not a paired
test and is not an acceptable substitute.

An absent-class IoU remains undefined when its union is zero. Per-image
deltas and bootstrap differences must expose undefined pairs and defined
sample/replicate counts; neither arm may quietly remove a different set of
images. Win/tie/loss summaries need the same paired denominator. Image-level
resampling is descriptive for this selected subset, not independent-pixel
resampling or a formal population-generalization guarantee.

## Evidence status

After the actual development and paired fresh-test reports were produced,
`tests/test_recognition_protocol.py` completed with **14 passed and 1 skipped**
(3.49 seconds on the validation machine). The skip is the optional independent
NPZ-to-original-PNG mask inspection because local prediction cache files were
not available in the default searched data directory. It is not a skipped
model result, fresh-test image, metric or leakage check. The audited runner
performed exact zero-bias mask comparisons for all 20 development examples,
and the report records `baselineMasksExact: true` for each.

Passing checks cover known-logit decoding, mathematical paired-bootstrap
fixtures, absence/undefined-class behavior, all 80 current image/SVG file
hashes, prior-example exclusion, fixed test-plan membership, development
grid aggregation/eligibility/optimality, source and artifact hash chains,
per-image deltas, pooled metrics and independently recomputed 1,000 matched
bootstrap replicates. No neural inference was performed by this independent
test suite.

Fresh files were acquired from the recorded Kaggle `qmarva/cubicasa5k`
version-4 original-member mirror. Six earlier reference members matched
officially acquired file hashes. The independent asset checks establish
that acquired files match the new manifest; they do not establish a full
mirror-archive MD5 match or claim an official published SHA256 for every new
member. Original noncommercial/share-alike conditions remain applicable.

## Measured outcome: combined candidate not promoted

The development-only grid selected `wall_bias=1.0`, `door_bias=1.0` at the
unchanged 768 maximum side. On development, Wall IoU increased from 0.717351
to 0.724871 and Door IoU from 0.500190 to 0.527077. All declared development
conditions passed before fresh-test evaluation.

The same frozen candidate produced the following actual fresh-test results:

| Target | Baseline IoU | Candidate IoU | Candidate minus baseline | Paired 95% resampling interval | Improved / worse images |
| --- | ---: | ---: | ---: | --- | ---: |
| Wall | 0.677899 | 0.672777 | -0.005123 | [-0.012683, 0.005255] | 11 / 9 |
| Door | 0.565177 | 0.586100 | +0.020923 | [0.005680, 0.033112] | 13 / 7 |

All 20 image pairs and all 1,000 bootstrap replicates had defined target IoU
differences for each target. Wall's 11 per-image wins do not contradict its
lower pooled IoU: image/union sizes influence the pooled ratio, while a win
count weights each image equally.

| Target | Baseline precision | Candidate precision | Baseline recall | Candidate recall |
| --- | ---: | ---: | ---: | ---: |
| Wall | 0.787120 | 0.750403 | 0.830088 | 0.866731 |
| Door | 0.825410 | 0.746833 | 0.641916 | 0.731419 |

The offsets increase recall and introduce additional false-positive pixels.
The fresh Wall IoU-gain condition and Wall precision floor fail. Therefore
`promotion.eligible` is **false**, and the combined candidate must not replace
the default baseline. This experiment supports an observed Door improvement
on these image pairs, not a verified improvement of both targets or every
floorplan. It does not establish door-instance detection accuracy or physical
accessibility.

The fresh test is now inspected evidence. Choosing a new Wall bias or a
Door-only variant from this result would be a new exploratory experiment;
that changed method would require another untouched evaluation set before
an independent improvement claim. The negative Wall result must remain in
the recorded development history.

Recorded evidence: [protocol](recognition_improvement/protocol.json),
[development grid](recognition_improvement/development_grid.json),
[frozen selection](recognition_improvement/selection.json), and
[paired fresh-test results](recognition_improvement/paired_test.json).
