# Compare automatic furniture arrangements under the same conditions

This experiment changes the browser furniture search and its explicit walking
preferences. It does not train a layout model, alter CubiCasa weights, rerun
floorplan recognition, or treat a heuristic score as learned quality. The
before snapshot is [RoomPlannerBeforeArrangement.html](../RoomPlannerBeforeArrangement.html).
Its optimizer and the existing three cleaned model-plan predictions are frozen
in [baseline.json](arrangement_improvement/baseline.json).

The [standalone comparison](../ArrangementComparison.html) now contains actual
source-bound results: eight development tasks and ten held-out arrangement tasks,
each with three fixed seeds. No neural inference was performed for this study.
The final holdout passed both the original benchmark gate and a separately
declared adaptive application policy. **The original development gate failed**;
that failure is preserved and was not retrospectively changed into a pass.

| Common-oracle holdout outcome | Previous search | Revised search |
|---|---:|---:|
| Best independently usable completion | 0.975 | 0.975 |
| Best nominal returned-request completion | 0.975 | 0.975 |
| Mean minimum fixed Door-approach coverage | 0.730776 | 1.000000 |
| Matched reachable Door-pair mean detour | 1.033493 | 1.001029 |
| First-returned independently usable completion | 0.875 | 0.975 |
| Mean independently feasible distinct alternatives | 2.633333 | 2.933333 |
| Median optimizer duration | 819.966 ms | 1,599.808 ms |
| Maximum optimizer duration | 3,373.949 ms | 6,162.356 ms |

Matched Door detour decreased by **3.141183% relative**, while representative
Door reachability remained 1.0. Both methods returned 90 alternatives across
the 30 held-out case/seed runs. There were no geometry or displayed-route
clearance errors, execution errors, timeouts, lost fixed Door pairs, or best
nominal/physical placement-count regressions. The revised method took about
1.95 times the median search duration; all calls remained within the unchanged
15-second bound. These durations measure isolated Node optimizer calls after
module load, excluding worker startup/transfer, independent oracle assessment
and separate counter collection. They are not full browser-interaction latency.

Completion is not 1.0: the oversized-request task returned three of four
requests for both methods, and the missing request remains in the denominator.
Nor are three raw alternatives always three certified alternatives. On the
known predicted-plan task `actual-03`:

| Candidate exception | Raw / certified distinct alternatives | Returned / independently served items | Fixed Door reachability |
|---|---:|---:|---:|
| Seed 2039, alternative 2 | 3 / 2 | 5 / 4 | 1.0 |
| Seed 2041, alternative 3 | 3 / 2 | 5 / 2 | 1.0 |

Those returned alternatives fail independent item-access certification despite
valid footprints and preserved Door routes. The page provides direct controls
to inspect them. Their app grid is 0.16 m and the common oracle graph is 0.10 m,
with separately defined finite-grid/ANY-SIDE access tolerances. The disagreement
is a measured limitation; neither proxy guarantees physical accessibility.

Actual evidence: [holdout summary](arrangement_improvement/holdout/summary.json),
[common assessments](arrangement_improvement/holdout/oracle.json), and
[source-bound method comparison](arrangement_improvement/holdout/comparison.json).

The initial development attempt was interrupted and retained in
[development/aborted.json](arrangement_improvement/development/aborted.json)
and its partial `runs.ndjson`. Separate VM counter calls reached the 15-second
cap, and one candidate development call timed out. That journal is not a
complete paired benchmark and has no valid aggregate or holdout conclusion.
Any subsequent measured development profile must remain separately identified;
do not overwrite the partial attempt or present it as a completed success.

## 1. Keep the inputs fixed

The benchmark contains 18 cases: eight development tasks and ten task
holdouts, each run with seeds 2039, 2040 and 2041. Each before/after pair uses
the same plan polygons and holes, scale, original furniture requests, dimensions,
room assignments, permitted rotations, preferences, locked poses, walking width,
seed and declared search limits. A task holdout is a held-out arrangement problem,
not a new unseen CNN dataset or an independently sampled house.

The source manifest for the retained model plans is
`dist/data/floorplans.json`, SHA256
`28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0`.
The baseline snapshot records commit `f7f508c`. The report must verify the
manifest, before-source and before-HTML bytes rather than assume that a later
file with the same name is the original baseline.

The cases distinguish two kinds of evidence:

- **Synthetic measured cases:** hand-authored geometry and known dimensions,
  suitable for controlled collision, narrow-passage, lock and capacity checks.
- **Tasks on existing real-image predictions:** actual retained neural geometry,
  with an explicitly assumed test calibration that maps the image width
  to 10 m. Those scales are not surveyed dimensions. Their stated meter values
  and clearance outcomes depend on that assumption and the reviewed polygons.

The input page must display the case kind and calibration status prominently.
It must not describe assumed 10 m scales as measured room dimensions. The same
prediction errors and scale assumptions are shared by both methods; matching
inputs does not establish that the source geometry is physically correct.

## 2. Separate footprints, fixed obstacles and walking access

The common external oracle in
[arrangement_oracle.py](../scripts/arrangement_oracle.py) uses GEOS geometry
operations rather than either optimizer's polygon predicates or scoring code.
It checks complete rotated furniture footprints against assigned rooms and
holes, walls, marked door-clearance regions, fixed fixtures and other furniture.
It checks unchanged dimensions/types, allowed rotations, duplicate or unknown
request IDs, and preservation of every locked request and pose.

A missing wall or door region is missing evidence, not a successful physical
collision check. The report should show which regions were supplied. Marked
door clearance is the region used by the experiment; it is not automatically
a reconstructed door leaf, full swing sector or accessibility requirement.

Walking is evaluated separately. A placement with no footprint overlap can
still block a door approach, disconnect a route, or leave a requested item
unserved. Display those failures even when the footprint badge is green.
Furniture access uses any reachable side; front-facing service orientation is
not imposed unless represented explicitly in reviewed clearance geometry.

## 3. Use common walking tasks, not incompatible internal scores

Both methods are assessed on the same external **0.10 m four-neighbor graph**
with the same declared walking-square width. A node is admitted only when its
whole walking square lies strictly inside the allowed floor and avoids static
obstacles. An edge also checks the entire swept square. Furniture then removes
intersecting nodes and edges. This is a conservative finite-grid proxy, not
continuous-path completeness, ergonomic ground truth or safety certification.

Fixed reference door-approach cell sets are prepared in empty supplied geometry
before either arrangement. They retain door IDs, adjacent room IDs and original
connected components. Door pairs use a shared empty-plan reference distance.
Unavailable doors and excluded pairs stay explicit; an absent task does not
become a perfect result. Service tasks bind the original request IDs and their
eligible door references so missing furniture is not silently removed from the
denominator.

Where an original component has no usable Door approach, the frozen oracle
can provide a labeled room-access fallback reference for item usability. This
is not evidence of access from a physical door. Fallback counts and kinds must
remain visible. The minimum door-approach coverage metric filters to actual
Door references; fallback sets do not become synthetic doors.

Read the oracle metrics together:

| Metric | Meaning and limitation |
|---|---|
| Request completion | Returned furniture / all original requests; omission is visible even if it opens a path |
| Door reachability | Fraction of the fixed eligible door tasks reached; undefined when no eligible task exists |
| Service request coverage | Original furniture requests reachable from an eligible fixed access reference (Door or labeled room fallback) / all requested items |
| Task reachability | Reached fixed door and service pairs / all such pairs; availability counts remain visible |
| Minimum approach coverage | Smallest retained fraction among fixed door-approach cell sets |
| Mean door detour | Current distance / empty-plan distance, averaged over reached door tasks only |
| Mean service distance | Door-to-any-side access distance among reached service pairs only |
| Minimum route clearance | Recorded minimum geometric clearance along independently recovered paths, within the supplied geometry and proxy |
| Displayed-route errors | Whether the app's own displayed segments fail the independent swept-square check |

A lower reached-only mean distance or detour is not an improvement if hard
tasks disappear. Show reachability, original request counts and coverage beside
those means. Undefined denominators remain `n/a`; unreachable tasks are failures,
not zero-length paths.

The headline detour comparison uses only identical Door-pair IDs reached by
both methods, not two independently chosen survivor sets. Door-pair losses and
gains, all-task coverage and original request completion remain separate guards.
Case inspection can show reached-only means as explicitly limited diagnostics.

The revised UI's own circulation quality is an explicit search proxy: walkable
retention 0.20, fixed-door route efficiency 0.45, minimum door-approach coverage
0.25, and door-to-any-side furniture access 0.10, renormalized over available
terms. Those internal preferences guide search. They are not the independent
oracle outcome, and old connectivity percentages are not the same metric.

## 4. Inspect an actual paired 2D overlay

The standalone page should show a shared plan coordinate system and viewport,
with room areas, walls, marked door clearance, fixtures, furniture labels and
lock states. Baseline and candidate overlays use the same original case and
selected seed. Distinguish the original starting pose from the old algorithm's
result; the word "before" must identify which one is shown.

The before/after diagrams must be generated from actual returned poses and
the common oracle's recovered paths. A few green path samples do not establish
all-task reachability. The current oracle records at most the first six reached
paths per alternative; that visualization limit must be disclosed separately
from the complete task metrics. Do not substitute the app's internal route
coordinates and label them independent oracle paths.

Every original furniture request stays in a visible table with its size, room,
rotation permission and lock state. Each alternative lists all unplaced request
IDs and recorded reasons. If the search did not record a reason, say so rather
than inventing mathematical infeasibility. A timeout or missing result is not
an empty successful room.

## 5. Compare distinct alternatives and account for search work

The bounded baseline selects the first acceptable position in its candidate
order. The revised candidate examines up to four feasible navigation candidates
within 20 trials and ranks the shortlist by the declared explicit preferences.
Both use the same 24-restart upper bound. That shared limit does **not** imply
equal work: the candidate can perform more geometry/navigation checks and take
longer. Report actual runtime, timeouts and work counters for both arms.

On the final held-out runs, mean dynamic candidate trials increased from
230.633333 to 644.333333, navigation calls from 254.633333 to 668.333333, and BFS
expansions from 394,944.733333 to 826,263.233333. Mean static probes were equal
at 3,725.6. Separate counter collection is excluded from measured optimizer
latency; it does not justify calling the two methods equal-cost.


Request count remains the primary selection criterion, followed by the declared
space/circulation/balance and actual room/preference terms. The report displays
the returned alternatives and scores without interpreting incompatible internal
scores as a before/after quality gain.

The oracle checks physical diversity by matching identical furniture copies
with Hungarian assignment. Swapping copy IDs or rotating a square must not
create a second layout. Locked furniture does not contribute to displacement.
The declared threshold is at least 0.30 m mean matched displacement/rotation
penalty among movable items.

The field `distinctFeasibleAlternatives` now requires independent geometry and
displayed-route validity, preservation of all original eligible Door tasks,
and service access to every placed item. The primary physical completion
counts independently served items only when geometry, displayed corridors and
all original Door tasks remain valid. Nominal returned counts and regressions
are retained separately; all original requests remain in the denominator. If fewer than three qualifying
physical arrangements are found, show the actual number and bounded-search
explanation; do not claim a proof that three arrangements are impossible.

The oracle records the first returned alternative and an explicitly chosen
representative. The final report must name the frozen comparison policy and
show which index it used for each arm. An interactive alternative picker may
inspect all stored outputs, but cannot change the aggregate evaluation policy.

## 6. Reproduce, then state the observed result and limits


Two decision rules are deliberately kept separate:

1. The original benchmark required at least a 2% relative matched-Door detour
   reduction, plus its geometry/completion/coverage/runtime guards. Development
   failed only that detour condition: 1.009841957 to 1.001633987 was a 0.812798%
   reduction. With a detour floor of 1, this development baseline allowed at most
   about 0.9746% reduction, below the 2% target. The failed original result
   remains in [development_v2/summary.json](arrangement_improvement/development_v2/summary.json).
2. After seeing development, a **separate adaptive application policy** was
   frozen at `2026-12-06T10:34:11.630137+00:00`, before any final holdout output.
   It preserved the other guards and the 15-second limit, required detour not
   to increase, mean minimum Door-approach coverage to gain at least 0.10,
   first-returned physical completion not to decrease, and no fixed Door pairs
   to be lost. Development passed all 11 conditions. The unchanged candidate
   and options were captured at `2026-12-06T10:34:54.783993+00:00`.

The holdout then passed the **original** 2% gate as well as all 11 separate
application conditions. That does not retroactively repair the development
failure or make the adaptive rule a policy chosen before any measurements.
The builder verifies policy/development-summary/source hashes, the development
application decision, captured selection and timing order before writing the
page. The policy is [decision_policy.json](arrangement_improvement/decision_policy.json);
the separate outcomes are [development application decision](arrangement_improvement/development_v2/application_decision.json)
and [holdout application decision](arrangement_improvement/holdout/application_decision.json).

Use the exact source-bound cases, protocol and outputs. Analyze development
tasks separately from task holdouts, and preserve every planned case/seed/method
row including failures. Three seeds are repeated searches of the same task,
not three independent houses. Any uncertainty summary must respect the task as
the grouping unit rather than treating every seed as independent evidence.

The final `ArrangementComparison.html` contains actual data and inline SVG,
styles and JavaScript. Opening the report requires no account, OpenAI API,
model download, package installation or external runtime file. Python/Node
reproduction of the experiment is separate and requires the documented
repository environment and the exact frozen evidence. No CNN inference is
needed for this arrangement-only comparison.

```text
python scripts/build_arrangement_comparison.py --development docs/arrangement_improvement/development_v2 --holdout docs/arrangement_improvement/holdout --selection docs/arrangement_improvement/selection.json
```

If the final development profile is stored in a different explicit directory,
pass that directory with `--development`, and use `--holdout` or `--selection`
when those paths differ. The page records the exact rebuild command it used.
An aborted development journal must never be chosen as a complete result folder.

The builder is a reporting step: it stops when paired results, source bindings,
separate decisions or independent assessments are absent or inconsistent. It
does not run a search, recompute a model prediction, or tune the policy.

To reproduce the fixed test rather than rebuild its report, use a new unused
output directory. This repeats an already inspected test and is a reproduction,
not a claim of another unseen sample:

```text
node scripts/compare_arrangements.cjs --partition holdout --candidate dist/optimizer-before-access.js --output-dir docs/arrangement_improvement/reproduction_holdout --confirm-holdout --selection docs/arrangement_improvement/selection.json --development-comparison docs/arrangement_improvement/development_v2/comparison.json
python scripts/arrangement_oracle.py --directory docs/arrangement_improvement --results-dir docs/arrangement_improvement/reproduction_holdout
python scripts/summarize_arrangements.py --directory docs/arrangement_improvement/reproduction_holdout --metadata docs/arrangement_improvement
python scripts/decide_arrangement.py --directory docs/arrangement_improvement/reproduction_holdout --policy docs/arrangement_improvement/decision_policy.json
python scripts/build_arrangement_comparison.py --development docs/arrangement_improvement/development_v2 --holdout docs/arrangement_improvement/reproduction_holdout --selection docs/arrangement_improvement/selection.json --output ArrangementReproduction.html
```


Results on these cases establish only the declared geometry and walking
proxy outcomes. It does not establish universally optimal packing, comfortable
daily movement, disability access compliance, complete real door swings, or
correct unrecognized structures. User scale correction and geometry review
remain part of the application. The team writes its own course presentation;
this report does not generate slides.
