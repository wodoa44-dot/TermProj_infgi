# A separate four-view Wall recognition experiment

This second experiment keeps the official CubiCasa CNN and checkpoint unchanged.
It tests whether rotated views help Wall recognition while retaining a separate
Door score adjustment. It is additional inference and decoding, not training or
fine-tuning. The complete first experiment and its failed promotion decision are
preserved in [RecognitionComparison.html](../RecognitionComparison.html) and
[its explanation](RECOGNITION_IMPROVEMENT.md).

The second experiment is complete: **both target IoUs increased, but Door's
precision decrease exceeded the frozen limit, so the combined candidate failed
promotion**. Retain baseline. No app deployment follows from these results.
The [standalone second comparison](../RotationComparison.html) shows the actual
before/after cases, all 20 image pairs and all room/icon classes.

The development-selected profile was `wall_alpha = 1`, `door_bias = 1`, and
input side 768, frozen at `2026-12-06T08:28:47.998264+00:00`. The same 20 second-test
images were scored with both methods:

| Target | Baseline IoU | Candidate IoU | Change | Precision before / after | Recall before / after |
|---|---:|---:|---:|---:|---:|
| Wall | 0.690185 | 0.741159 | +5.0975 percentage points | 0.827582 / 0.856778 | 0.806095 / 0.845971 |
| Door | 0.543822 | 0.558856 | +1.5034 percentage points | 0.817062 / 0.721448 | 0.619218 / 0.712622 |

Wall precision and recall both improved. Door recovered more truth pixels, but
its false-positive pixels increased from 37,749 to 74,916 while missed Door
pixels fell from 103,679 to 78,247. Door precision decreased by **0.095614
(9.5614 percentage points), beyond the declared 0.08 limit**. The `DoorPrecision`
condition failed; the other five promotion conditions passed. A higher IoU alone
does not override the protection condition.

The 1,000 matched-image resamples gave descriptive pooled-IoU-change intervals
of +2.7724 to +6.8386 percentage points for Wall and +0.3936 to +3.1907 for Door.
Wall improved on 18 image pairs and decreased on 2; Door improved on 17 and
decreased on 3. These are fixed-subset, pixel-level measurements, not a
population guarantee or a whole-door detection benchmark.

Source: [the second paired report](rotation_improvement/paired_test.json),
[frozen selection](rotation_improvement/selection.json), and
[development grid](rotation_improvement/development_grid.json). The first
experiment's test scores are not this table's baseline, and its test images
are excluded from this experiment.

## Step 1. Learn from the first experiment without reusing its test

The first experiment added a fixed +1 score to both Wall and Door. On its 20 new
test images, Door IoU increased by 2.0923 percentage points, while Wall IoU
decreased by 0.5123 percentage points. Both precisions fell. The candidate failed
the declared Wall gain and precision conditions, so it must not replace the
baseline. Recovering more target pixels alone was insufficient.

That observation motivates a different Wall hypothesis: the same drawing viewed
at several orientations may produce complementary Wall evidence. It does not
prove that an ensemble will help. The second method needs another unseen test
sample because the first new test has now informed the investigation.

## Step 2. Use the same model at four orientations

1. Apply the original image handling, resize limit 768 and RGB normalization.
2. Use the original forward pass and three more passes after rotating the same
   resized input tensor by 90, 180 and 270 degrees.
3. Interpolate each view's room logits to that view's original image dimensions.
4. Convert room logits to softmax scores and retain the Wall class map.
5. Invert each quarter-turn so all Wall maps refer to the same original pixels.
6. Average the four aligned Wall maps in FP32.

The 44 model channels remain 21 junction heatmaps, 12 room classes and 11 icon
classes. Wall is local room class 2; Door is local icon class 2. The current
semantic exporter does not consume the junction channels. No annotation is used
to produce the ensemble evidence.

The code is [rotation_wall.py](../floorplan_backend/rotation_wall.py). It runs
four total CNN forwards: the original and three additional orientations. This
extra computation must be counted; cached grid decoding is not full live
inference latency.

## Step 3. Blend Wall evidence and keep Door separate

At every original image pixel:

```text
mean_wall = mean(four inverse-aligned Wall scores)
mixed_wall = (1 - wall_alpha) * original_wall + wall_alpha * mean_wall
non_wall_class_score = (1 - mixed_wall) * original_non_wall_relative_share
adjusted_door_logit = original_view_door_logit + door_bias
```

The non-Wall room classes keep their original relative proportions; they share
the score mass remaining after the new Wall score. The method does not ensemble
their labels or the icon head. Consequently, another room class can still gain
or lose pixels when Wall competition changes.

`wall_alpha = 0` preserves original Wall decoding; `wall_alpha = 1` uses the
four-view Wall mean. At `wall_alpha = 0` and `door_bias = 0`, room/icon masks and
confidence arrays must exactly reproduce the baseline. Alpha is a mixing
coefficient, not the Wall logit offset from the first experiment.

Door still uses the original-view logits with a selected offset. The averaged
or softmax-derived scores are not empirically calibrated reliability estimates
and do not establish physical wall continuity or safe door clearance.

## Step 4. Select on development only, under an explicit V2 policy

The [frozen protocol](rotation_improvement/protocol.json) uses the same retained
20 official validation images. Alpha and Door offset each use the grid
`0, 0.25, 0.5, 0.75, 1`, giving 25 combinations. The grid reuses actual inference
evidence; it does not train 25 models.

| Development condition | Wall | Door |
|---|---:|---:|
| Minimum IoU increase | 0.002 | 0.01 |
| Maximum precision decrease from the paired baseline | 0.05 | 0.08 |

The maximum non-target mean-IoU decrease is 0.01 per head, excluding local classes
0 and 2 and omitting undefined IoUs. Among eligible combinations, select the
largest equal mean Wall/Door IoU; ties prefer smaller alpha plus absolute Door
offset. Freeze that choice before the second new test.

V2 deliberately uses **relative precision-drop budgets without V1's absolute
precision floors**. This change is recorded before second-test inference. On
the retained development inputs, baseline precision was 0.865615 for Wall and
0.782971 for Door, giving relative thresholds 0.815615 and 0.702971. Those are
already stricter than V1's absolute floors 0.80 and 0.70, so removing the floors
does not weaken development eligibility on these particular inputs. The final
test policy still differs and must not be described as an identical V1 gate.

## Step 5. Evaluate both arms on another new paired test sample

The second test plan identifies 20 new official-test folders with IDs
`rotationtest_01` through `rotationtest_20`. It excludes all 63 earlier image
identities: the previous 40 evaluation images, three original demonstrations,
and 20 first-experiment test images. The same retained validation examples may
be reused for development; new test examples must remain separate.

The phased evidence is `development_manifest.json`, `test_plan.json`, acquired
`manifest.json`, `protocol.json`, `development_grid.json`, `selection.json` and
`paired_test.json` under [rotation_improvement](rotation_improvement/).
Hashes bind the exact source files, official checkpoint, selected profile,
input images, SVG annotations, pre-inference test plan and frozen development
selection. The complete manifest must retain every original development record
and every planned new test identity.

For each new image, baseline uses unrotated decoding, alpha 0 and Door offset 0.
Candidate uses the frozen alpha and Door offset with its four-view Wall evidence.
Both are scored against the same SVG truth. Report IoU, precision, recall,
support/predicted pixels, false-positive/missed pixels and every other class.
Show the actual original, prediction, truth and error comparisons, including
the lower paired changes rather than only attractive examples.

Fresh test files are acquired individually from Kaggle `qmarva/cubicasa5k`
version 4. Six earlier reference members matched their verified official hashes;
this is not full mirror-ZIP checksum verification or an independently verified
official hash match for every fresh member. Every acquired image and annotation
has its actual SHA256 and source URL recorded in the manifest.

## Step 6. Read accuracy, uncertainty and compute together

The fresh-test promotion gate requires both target IoUs to improve while meeting
the predeclared relative precision and non-target budgets. If either target or
protection condition fails, retain baseline. Do not retune on this test. No
change is deployed merely because its report exists.

Aggregate metrics pool confusion counts over the same paired images. The 1,000
image-resampling replicates use matching image indices for both arms before
calculating pooled IoU differences. Intervals describe this fixed small subset;
they are not a population guarantee. Undefined denominators remain explicit.

Four-view timings include extra inference. The report separates added-view
durations, cached/choice decoding and any independently measured full live
calls. It does not claim the candidate has baseline cost. Pixel metrics also do
not establish whole-door detection, wall topology or furniture-layout safety.

The recorded sum of the three added view durations per second-test image had a
median of **13.587356 seconds**, with range **5.388919–28.743438 seconds**. This
scope includes extra view forwards, room-logit interpolation, Wall softmax,
inverse rotation and transfer. It excludes original-view evidence/binding,
annotation parsing, choice decoding and report export. Independent complete-call
baseline/candidate latency measurements are **pending**; these component times
cannot establish an end-to-end speed ratio.

Run `python scripts/build_rotation_comparison.py` to reproduce
`RotationComparison.html` from the completed evidence. The builder refuses missing or inconsistent evidence
and never tunes or runs a model. The generated report embeds images, JavaScript
and styles; opening it requires no account, API key, model download or package
installation. Reproducing the inference remains a separate Python workflow.

The team prepares its own presentation under the assignment's no-LLM-slides
rule. This report is an educational application artifact, not a slide deck.
