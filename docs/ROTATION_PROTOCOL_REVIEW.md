# Independent review: rotation-assisted Wall experiment (V2)

This is a second experiment, not a replacement of the recorded first study.
V1 improved Door IoU but reduced Wall IoU on its fresh test and failed its
promotion rule. Its reports and negative outcome must remain available.

V2 keeps the official checkpoint, original RGB normalization and 768 maximum
input side. It tests a new Wall decision source: four orthogonal views from
the same CNN, followed by a development-selected probability blend. Door
uses the existing original-view score-offset decoder. No weights are trained
or fine-tuned.

## Alignment and class semantics

The implementation first computes the unchanged original-view evidence. It
then quarter-turns the already resized input tensor by 90, 180 and 270 degrees.
For each extra view, room logits are interpolated to that view's **original
image dimensions** before Wall softmax scores are inverted spatially.
Width/height swap for odd quarter turns. Exact inverse quarter turns then
restore the original pixel grid; no further resampling is performed there.

Wall is a rotation-invariant semantic label, so these scalar score maps need
spatial inversion only. This does not average orientation-coded junction
channels or reproduce the upstream full polygon-reconstruction pipeline.
The original 21 junction channels remain unused by the application's contour
geometry, as in the preserved baseline.

Independent tests use explicitly written asymmetric 2-by-3 maps for all four
orientations, avoiding an inverse test that merely generates both sides with
the same rotation call. Source inspection also confirms interpolation to the
rotated original size before inversion.

## Score mass, ties and baseline preservation

Let `p` be the original Wall probability, `q` the four-view average and
`alpha` the selected mixing weight. The new Wall score is
`s = (1 - alpha) * p + alpha * q`.

For every non-Wall class, preserve its original probability relative to the
other non-Wall classes, assigning their total mass to `1 - s`. The helper
stores the sum of exponentials relative to the best non-Wall logit, so the
winning non-Wall score is `(1 - s) / other_exp_sum`. This is equivalent to
reconstructing the complete redistributed class distribution for its winner.

Known-logit tests independently reconstruct that full distribution for all
five alphas, verify total mass 1, compare winners/confidence, and check exact
ties against lower/higher class indices. At `alpha=0`, the helper explicitly
returns the original Wall mask and confidence without reconstruction, retaining
the finite-precision softmax baseline. With Door bias 0, the original Door
head is also unchanged. Averaged and redistributed scores are not validated
reliability estimates or physical-safety probabilities.

## Data boundary and changed precision policy

The same 20 official-validation images are used for development. The second
fresh 20-image test excludes all **63 previously inspected images**: the
original three demonstrations, the first 40-image development/holdout manifest
and V1's additional 20 test images. Byte hashes and official paths are checked,
and the second test is fixed by its plan before V2 development selection.
Underlying-building duplicates beyond byte/path identity are not certified.

The alpha grid and Door-bias grid are both `[0, 0.25, 0.5, 0.75, 1]`, producing
25 combined profiles from separately evaluated semantic heads. Each candidate
must meet both development IoU gains, relative precision-drop limits and
the budget for true non-target mean IoU (excluding class 0 and class 2).

V2 explicitly changes one policy from V1: there is no additional absolute
precision floor. Maximum development-relative drops remain 0.05 for Wall and
0.08 for Door. On these development images, relative thresholds of 0.815615
and 0.702971 are already stricter than V1's absolute 0.80 and 0.70 floors, so
the development eligibility test is not loosened by that change. The fresh
test rule is nevertheless different and must be described honestly. It is
fixed before the second fresh test; V1's failed outcome is not reclassified.

## Fair comparison includes extra computation

Baseline quality comes from one unchanged, unrotated CNN view. Candidate
Wall evidence requires **four CNN forwards**. Identical images, annotations,
checkpoint and input limit make the accuracy comparison paired, but do not
make inference cost equal. View count, rotated dimensions, additional-view
time and whole-evidence time must remain visible in reports.

Decode-only or cached timing cannot be presented as live inference latency.
A separate complete-call comparison must include all extra forwards and
the chosen decoding on the same hardware. Four forwards do not by themselves
establish an exact fourfold time or memory multiplier.

The paired bootstrap resamples each image index once for both arms, computes
pooled class IoU separately, and then subtracts candidate minus baseline.
Independent tests reuse V1's known mathematical properties against the V2
runner: identical arms have exactly zero difference intervals, a constructed
constant paired gain has a zero-width interval at that gain, and absent-class
pairs remain undefined. Fresh actual metrics will be independently recomputed
from raw confusion matrices; no unpaired-interval subtraction is used.

## Evidence status

After actual development and second-fresh-test reports were produced,
`tests/test_rotation_protocol.py` completed with **16 passed and no skips**
(7.37 seconds on the validation machine). Checks cover all 63 prior-image
exclusions, all 80 current image/SVG hashes, four orientation fixtures, five
score-mass/tie/blend fixtures, three paired-bootstrap properties, the actual
development decision, four-view computation metadata and the fresh paired
result. The independent tests perform no new neural inference.

The selected development profile is `wall_alpha=1`, `door_bias=1`, maximum
side 768. Wall IoU increased from 0.717351 to 0.759810 on development; Door
IoU increased from 0.500190 to 0.527077. All development conditions passed.

Source/protocol/manifest/test-plan hashes, development selection chronology,
per-image deltas, pooled metrics and all 1,000 paired bootstrap replicates were
independently checked. The candidate and baseline use the same 20 second-fresh
test images; they are different inputs from V1's fresh test, so the V1 and V2
aggregate values are not a direct same-image model comparison.

## Actual second-fresh-test results

| Target | Baseline IoU | Candidate IoU | Candidate minus baseline | Paired 95% resampling interval | Improved / worse images |
| --- | ---: | ---: | ---: | --- | ---: |
| Wall | 0.690185 | 0.741159 | +0.050975 | [0.027724, 0.068386] | 18 / 2 |
| Door | 0.543822 | 0.558856 | +0.015034 | [0.003936, 0.031907] | 17 / 3 |

All 20 image pairs and all 1,000 paired resamples have defined target IoU
differences. These descriptive intervals support the recorded subset
comparison, not a population-wide or door-instance accuracy guarantee.

| Target | Baseline precision | Candidate precision | Baseline recall | Candidate recall |
| --- | ---: | ---: | ---: | ---: |
| Wall | 0.827582 | 0.856778 | 0.806095 | 0.845971 |
| Door | 0.817062 | 0.721448 | 0.619218 | 0.712622 |

Both target IoUs improve on these observed pairs. Wall precision and recall
also improve. Door recall increases, but its precision falls by 0.095614,
exceeding the predeclared maximum 0.08 drop. The other fresh-test conditions
pass. Consequently **`promotion.eligible` is false**: the combined candidate
must not replace the default baseline under the frozen deployment rule.

Reporting improved Wall/Door IoU is justified for this subset; reporting that
every recognition-quality requirement passed would be false. The additional
false-positive Door pixels and the cost of three extra CNN forwards must
remain visible in any comparison. The same inspected second-fresh test may
not be used to retune Door bias and then described as an untouched validation
of that changed profile.

Recorded evidence: [protocol](rotation_improvement/protocol.json),
[development grid](rotation_improvement/development_grid.json),
[frozen selection](rotation_improvement/selection.json), and
[second-fresh paired result](rotation_improvement/paired_test.json).
