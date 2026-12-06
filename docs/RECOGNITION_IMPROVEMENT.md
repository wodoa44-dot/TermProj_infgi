# Door and wall recognition: a controlled decoder comparison

This work tests a targeted **class-score adjustment** after the unchanged
CubiCasa CNN. It is not training, fine-tuning, a new architecture, or evidence
that model confidence has become calibrated. The old model-analysis report
and its measurements remain separate.

The first controlled experiment is complete: **Door IoU increased, Wall IoU
decreased, and the fixed candidate failed the declared promotion gate**.
Retain the baseline; this report does not deploy the candidate into the app.
The [standalone comparison](../RecognitionComparison.html) preserves this
outcome even if later experiments investigate a different method.

The development-selected offsets were Wall +1 and Door +1, at input side 768.
They were frozen before inference on the 20 fresh test inputs. On those exact
same inputs, the measured target results were:

| Target | Baseline IoU | Candidate IoU | Change | Precision before / after | Recall before / after |
|---|---:|---:|---:|---:|---:|
| Wall | 0.677899 | 0.672777 | -0.5123 percentage points | 0.787120 / 0.750403 | 0.830088 / 0.866731 |
| Door | 0.565177 | 0.586100 | +2.0923 percentage points | 0.825410 / 0.746833 | 0.641916 / 0.731419 |

Both recalls increased, while both precisions decreased. Recovering additional
target pixels was therefore not sufficient for both IoUs to improve. The Wall
gain and precision conditions failed; the other four declared test conditions
passed. Door's precision decrease was 0.078577, close to its declared maximum
0.08 decrease, so its IoU gain should be read with that tradeoff.

The 1,000 matched-image resamples gave descriptive pooled-IoU-change intervals
of -1.2683 to +0.5255 percentage points for Wall and +0.5680 to +3.3112 for Door.
Wall improved on 11 image pairs and decreased on 9; Door improved on 13 and
decreased on 7. A majority of image wins can coexist with a negative pooled
pixel IoU change because the aggregate pools confusion counts rather than
averaging image scores. These intervals describe the fixed small subset;
they do not establish population-wide reliability or whole-door accuracy.

Source: [the complete first paired report](recognition_improvement/paired_test.json),
[frozen selection](recognition_improvement/selection.json), and
[development grid](recognition_improvement/development_grid.json). Runtime
in this report shares one CNN forward per input between both decoders; decoder
or cache timings are not independent full live-inference latency measurements.

## Step 1. Understand the observed problem

In the previously inspected 20-image test subset, Door pixel precision was
0.808191 and recall was 0.597617; Wall precision/recall were 0.858959/0.816791.
These are historical diagnostic measurements, not the baseline scores of the
new paired test. They suggest investigating missed target pixels, especially
doors, but they do not prove that a score adjustment will help.

Source: [the previous evaluation](model_evaluation/holdout_selected.json).

Precision asks how many pixels labeled Door really are Door. Recall asks how
many true Door pixels were recovered. Neither is a whole-door detection rate.
We need both: recovering missed doors while creating many false doors could
make the planner less useful.

## Step 2. Keep the model and inputs fixed

Both arms must use the same original image and SVG annotation hashes, official
checkpoint, source architecture, input size, RGB normalization and label
mapping. No model weight is updated. The CNN's evidence is shared or otherwise
verified identical between decoders, so different images or input resolutions
cannot explain an apparent gain.

The 44 channels are still 21 junction heatmaps, 12 room-class logits and
11 icon-class logits. The current semantic exporter does not consume the
junctions. Wall is local class 2 of the room head; Door is local class 2 of the
icon head. These are different heads, so the two offsets have separate roles.

## Step 3. Adjust a target score, then let the classes compete again

At a pixel, the decoder chooses the largest class score. The candidate adds
one fixed offset to the Wall score and another to the Door score before
class selection. Other class scores and CNN weights stay unchanged.

A positive offset makes the target more competitive. It can recover missed
target pixels, and it can also steal pixels from another class and create
false positives. A negative offset does the reverse. An offset of zero must
reproduce baseline decoding. This is a decoder adjustment; it is not a learned
correction or a guarantee of reliable probabilities.

The development grid must record the actual tested offsets and all relevant
metrics. A fixed setting is selected using development images only, with
explicit protection for precision and other classes. The selected offsets
are then frozen before evaluating new test images.

The [declared protocol](recognition_improvement/protocol.json) sets the following
rules. These are **acceptance conditions, not achieved results**:

| Rule | Wall | Door |
|---|---:|---:|
| Minimum development IoU gain | 0.002 (0.2 percentage points) | 0.01 (1 percentage point) |
| Minimum precision | 0.80 | 0.70 |
| Maximum precision decrease | 0.05 (5 percentage points) | 0.08 (8 percentage points) |

Each target's declared offsets are -1, -0.5, 0, 0.5, 1, 1.5 and 2, giving
49 paired combinations. Non-target mean IoU may fall by no more than 0.01;
it excludes Background/Empty and the target class, with undefined IoUs omitted.
Among eligible pairs, maximize equal mean Wall/Door IoU and prefer smaller
total absolute offsets for a tie. Input size remains 768. The fresh-test
promotion gate requires both target IoUs to improve within the declared
precision/non-target budgets; otherwise retain baseline decoding.

## Step 4. Compare before and after on the same new test images

The new test must exclude the original three demonstration images and the
20 test images already inspected in the earlier report. Each new image has
both baseline and selected-candidate results against the same SVG truth.
Both methods contribute to aggregate results on the exact same sample.

The records are frozen in stages. `development_manifest.json` identifies the
20 existing validation inputs. `test_plan.json` identifies the new test
folders and exclusions before any new-test inference. After legal acquisition,
`manifest.json` adds the acquired image and annotation hashes while retaining
every development record. The development report and selection bind the
development manifest and test plan; the paired test binds the complete
manifest, original development manifest, protocol, frozen selection and exact
source hashes. Missing evidence must stop report generation rather than be
replaced with old test results.

The retained development files came from the official Zenodo archive. The fresh
test files were acquired individually from the `qmarva/cubicasa5k` Kaggle
version-4 mirror after the official download repeatedly timed out. Six reference
members (image and SVG from each of the original three examples) matched the
previously verified official hashes. Each acquired fresh image and annotation
has its own recorded SHA256. This is **not** full mirror-ZIP checksum verification
or an independently verified official hash match for every fresh member. The
[complete source manifest](recognition_improvement/manifest.json) records the
actual acquisition, reference checks and per-file identities.

For each target class, show baseline and candidate IoU, precision, recall,
ground-truth support and predicted pixel counts. Where confusion counts are
available, report false-positive and false-negative pixels directly. Include
the other room/icon classes, because increasing Wall or Door can reduce
another class's score.

## Step 5. Inspect successes and regressions

Show the original image, baseline, candidate, ground truth and error maps.
Include positive, typical and negative paired changes rather than selecting
only attractive examples. Picking cases after evaluation is acceptable for
visual explanation when clearly disclosed; it must never change the evaluated
sample or the aggregate metric.

The error map marks pixel disagreement. It is not a direct measure of door
usability, continuous wall topology, door-swing clearance or furniture-layout
safety. A human must still review the resulting geometry.

## Step 6. Interpret a paired result honestly

Report absolute metric changes in percentage points. If uncertainty is
estimated by image resampling, each sampled image index must be used for both
arms before calculating the pooled metric difference. Independent resampling
of the arms would lose the pairing. Undefined denominators must remain
explicit rather than silently becoming zero or one.

Any result applies to this fixed subset and decoder setting. It is not the
full CubiCasa benchmark or a guarantee for other houses. If the candidate
fails the declared acceptance rule, retain the baseline and report the
failure. No positive gain should be invented, and no test-based adjustment
should be presented as an unseen test.

The team should be able to explain: what changed, what stayed fixed, which
data chose the setting, which data measured it, what improved and what became
worse. These notes are not a presentation deck; the team authors its own
course slides.

Build the educational page from the completed recorded evidence and comparison
PNGs with `python scripts/build_recognition_comparison.py`. The builder checks
the frozen identities, hashes and pooled confusion counts. It never performs
inference or chooses offsets. The finished HTML embeds its images, scripts
and styles, so viewing the report requires no model, package installation,
account, API key or additional download. Reproducing the model experiment
remains a separate Python workflow with the documented dataset and checkpoint.
