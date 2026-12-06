# Independent review: conservative recognition experiment (V3)

This is a third, adaptively planned experiment. V1's global Wall offset failed
its fresh-test Wall requirements. V2's rotation-assisted method improved both
fresh-test target IoUs but exceeded its Door precision-loss budget. Those
reports and failed promotion decisions remain part of the development history.

V3 keeps the V2 prediction algorithm and official checkpoint unchanged. It
tightens the allowed Door precision drop from 0.08 to 0.04, with the Wall
drop budget remaining 0.05. This new policy applies to development selection
and the third fresh-test promotion check. It was motivated by earlier failures,
so it must not be described as a policy planned before all prior test inspection.
The new third test remains untouched when this new selection is frozen.

## Exact development reuse is not a new prediction measurement

The same 20 official-validation images and V2's actual five Wall-alpha/five
Door-bias head variants are reused. The V3 development phase applies its new
decision policy to those recorded pixel confusion matrices. It performs no new
CNN forward, prediction export or timing measurement.

Independent checks establish exact equality with the referenced V2 report for
`headResults`, `baseline`, `samples`, `sourceBinding` and checkpoint hash. The
original measurement's source hashes, environment, creation time and manifest/
protocol hashes are retained separately in `developmentReuse`. V3 orchestration
has its own source hashes. `predictionRecomputed` is explicitly false; old
per-image timing fields are attributed to V2 rather than presented as new V3
measurements.

The source selection path reads the development report, not either earlier
fresh-test metric report. This does not erase the adaptive choice of the new
policy: prior failed tests influenced that policy, while the selected profile
is calculated only from development measurements under the frozen V3 rule.

## Frozen third test and leakage checks

The third test plan uses seed 2042 and 20 official-test images balanced 7/7/6
across the official quality folders. It excludes all **83 previously inspected
image identities and original image hashes**, including the earlier development
images, demonstrations and both recognition-study test sets.

The full acquired manifest must retain the preselected IDs/official folders.
Actual PNG/SVG bytes are checked against recorded hashes before evaluation.
No replacement images are chosen using recognition scores. Byte/path checks
do not certify that differently encoded images never show the same building.
The small quality-balanced subset is not a random sample of every floorplan.

## Independently verified development choice

All 25 development combinations were checked against the declared target gains,
relative precision limits and true non-target mean-IoU budgets. Maximum target
score and the lower-complexity tie rule were verified independently. The selected
profile is `wall_alpha=1`, `door_bias=0.5`, maximum input side 768.

| Development target | Baseline IoU | Selected IoU | Baseline precision | Selected precision | Baseline recall | Selected recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall | 0.717351 | 0.759810 | 0.865615 | 0.889108 | 0.807252 | 0.839351 |
| Door | 0.500190 | 0.519543 | 0.782971 | 0.751264 | 0.580702 | 0.627479 |

The development Door precision drop is 0.031707, below the new 0.04 limit.
These numbers are rescored selections from V2's real development predictions,
not a newly measured improvement on independent images.

Wall processing still requires four CNN views, compared with one original view
for the baseline. The new Door bias does not remove that overhead. Decoder-only
timing and the old development timings cannot establish new full-call latency.
The separate recorded complete-prediction timing run used three preselected
development images (indices 0, 9 and 19), warmed the shared CNN with one original-view prediction and alternated the
serial baseline/candidate order. Its median was 3.773433 seconds for baseline
and 18.621441 seconds for the candidate, a ratio of 4.934881 on this machine.
This includes prediction and the candidate's four forwards/binding/decoding;
it excludes ground truth, polygon export, cache I/O and HTTP. Three examples
do not establish general application latency or a hardware-independent ratio.

## Current evidence status

After actual third-test inference, `tests/test_conservative_protocol.py`
reports **6 passed with no skips** (0.55 seconds on the validation machine).
Passing checks cover the 83
prior-image exclusions, official membership and fixed third-test plan, all 80
current image/SVG hashes, exact development-data/provenance reuse, complete
25-profile eligibility/optimality, source/artifact hash binding and independent
recalculation of the matched three-example timing medians and ratio.

The third fresh-test report's per-image and pooled class metrics, improvement
counts, all 1,000 matched-image bootstrap differences, promotion conditions and
the full frozen-evidence chain were independently recomputed. These tests
performed no additional neural forwards and did not modify measured reports.

## Actual third fresh-test outcome

| Target | Baseline IoU | Candidate IoU | Candidate minus baseline | Paired 95% resampling interval | Improved / worse images |
| --- | ---: | ---: | ---: | --- | ---: |
| Wall | 0.688554 | 0.744911 | +0.056357 | [0.036144, 0.072931] | 18 / 2 |
| Door | 0.519400 | 0.532424 | +0.013024 | [0.003689, 0.020679] | 15 / 5 |

Both targets have defined comparisons for all 20 images and all 1,000 paired
resamples. The baseline and candidate use identical images, annotations,
checkpoint and original-size label grid. Candidate Wall evidence uses the
additional rotations described above; this is not an equal-computation trial.

| Target | Baseline precision | Candidate precision | Baseline recall | Candidate recall |
| --- | ---: | ---: | ---: | ---: |
| Wall | 0.823732 | 0.852739 | 0.807538 | 0.854883 |
| Door | 0.766986 | 0.729135 | 0.616715 | 0.663696 |

Wall IoU, precision and recall improve on this subset. Door IoU and recall
improve, while precision decreases by 0.037851, within the frozen 0.04 limit.
The true non-target mean-IoU budgets also pass for both heads. Consequently
all six declared fresh-test checks pass and **`promotion.eligible` is true**.
The recorded experiment supports promoting this selected profile under its
declared rule; delivery/API integration is verified separately.

The Door precision tradeoff and roughly fivefold measured prediction-time
cost remain part of the result. This is not improvement of every metric or
every image. Earlier V1/V2 failures remain reported, and these adaptively
planned experiments on small quality-balanced subsets do not establish a
population-wide accuracy guarantee, door-instance accuracy or physical safety.
The paired intervals are descriptive resampling intervals for these matched
images, not a reason to erase the development history or tune on the third test.

Recorded evidence: [protocol](conservative_improvement/protocol.json),
[reused development grid](conservative_improvement/development_grid.json),
[frozen selection](conservative_improvement/selection.json), and
[third-test plan](conservative_improvement/test_plan.json). The separate
[complete-prediction timing record](conservative_improvement/timing.json)
binds to this selection's exact hash.
The [actual third paired report](conservative_improvement/paired_test.json)
records all per-image target deltas, raw confusions and the promotion decision.
