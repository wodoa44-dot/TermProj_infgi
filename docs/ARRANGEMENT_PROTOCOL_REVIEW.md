# Independent arrangement evaluation review

The selected arrangement implementation passes the separately frozen application
policy on ten held-out tasks. It also passes the original benchmark gate on those
tasks. The original development gate failed its 2% Door-detour target and remains
unchanged in `arrangement_improvement/development_v2/summary.json`.

This evaluates automatic furniture arrangement on fixed geometry. It does not
rerun the CNN, establish recognition accuracy, or demonstrate real-world safety.

## Fixed comparison and independent geometry

- The historical optimizer is the exact published `f7f508c` source in
  `dist/optimizer-baseline.js`, SHA-256
  `30a0fb4a5c94a1145167b2aa3c1d52fc1fa35156078b0edef2662a0088742c38`.
- The candidate source SHA-256 is
  `dba8d5c57f77fa1f9fe8e4732098a9e5e0b5afc91140f5dcdb1684d0dbd1c1fd`.
- The same three existing cleaned model plans and clearly synthetic fixtures
  form eight development tasks and ten held-out tasks. Development uses two
  actual plans and six synthetic tasks; holdout uses the third actual plan and
  nine synthetic tasks. These are held-out **arrangement tasks**, not twenty or
  thirty independent unseen real homes. The actual plan images were already
  known to the project.
- Each task has four to eight furniture requests. Both methods receive the same
  plan bytes, requested dimensions, locks, scale, seeds 2039/2040/2041, 24
  restarts, and maximum 20 candidate trials. Inputs retain holes, fixed fixtures,
  narrow passages, disconnected areas, a rotated lock, and an oversized request.
- Actual-plan image width is assumed to represent 10 m for this benchmark. It
  is not a surveyed dimension. Synthetic plans use an explicit 100 pixels/m.
- All cases and references were frozen before optimizer results. The final
  protocol includes a documented measurement revision: a slow contextified-VM
  counter attempt was aborted, preserved, and replaced with native in-memory
  CommonJS instrumentation. A geometry-cache implementation detail was also
  recorded before the final development run. Criteria and task geometry stayed
  fixed. The aborted run is not counted as a fair method measurement.

`scripts/arrangement_oracle.py` uses Shapely/GEOS rather than the optimizer's
polygon implementation, navigation graph, or quality score. It checks exact
furniture footprints, assigned-room containment, walls, Door polygons, fixtures,
holes, furniture collisions, requested dimensions, and unchanged locked poses.
Walking paths use a separately constructed 0.10 m grid with a complete 0.50 m
walking square and full swept-edge containment. Displayed optimizer route
segments receive the same independent physical containment check.

Door references are sets of eligible approach cells fixed on empty geometry,
resolved by adjacent room and original component. They do not claim to separate
every normal side of a Door within one room. Original disconnected or missing
references are disclosed and excluded identically in both methods. Service access
is possible from any side of a furniture perimeter; the input has no front-side
orientation. Components with no available Door receive fixed room-access
fallbacks for usability, excluded from Door-route efficiency.

Every requested furniture item remains in the completion denominator, including
unplaced items. Independent feasible completion additionally requires physical
validity, preserved original Door tasks, and service access. Raw placed counts
remain visible. A fully feasible alternative must serve all of its placed items.
Hungarian matching of interchangeable copies prevents swapped chair IDs from
creating artificial diversity; a square rotated 90 degrees is also unchanged.

## Preserved original failure and adaptive application policy

The original rule required at least 2% improvement in mean matched Door-pair
detour, in addition to geometry, placement, coverage, and runtime guards. The
development baseline detour was 1.009841957. Since 1 is the empty-grid shortest
route lower bound, its theoretical relative reduction ceiling is only
0.974604%. The observed development improvement was 0.812798%. This explains
the development failure; it is not evidence about a held-out ceiling.

After development, `decision_policy.json` explicitly introduced a separate
application-usefulness decision: retain the seven other original guards, require
nonincreasing matched detour, at least 0.10 absolute gain in mean minimum Door
approach coverage, nonlower first-returned feasible completion, and zero lost
fixed Door pairs. This is an adaptive development decision, not a successful
original development benchmark or an independently prespecified original aim.

The policy was frozen at 10:34:11.630137 UTC on 2026-12-06. Selection bound its
hash, the development summary and decision, unchanged candidate code, options,
and all source/task hashes at 10:34:54.783993 UTC. The holdout execution started
at 10:34:54.929 UTC, after that selection. No holdout result was used to adjust
the policy, candidate, task geometry, or comparison budget. Both original and
application decisions are retained in separate report fields.

## Actual paired measurements

Equal weight is given to every case/seed. A representative is the independently
selected best returned layout; first-returned behavior is reported separately.
Detour means compare only the same frozen Door-pair IDs reached by both methods.
Zero lost pairs and separate coverage guards prevent a conditional-distance
improvement from hiding lost routes. Cases without a static eligible Door task
are excluded from that metric for both methods and remain in request completion.

| Measure | Development baseline → candidate | Holdout baseline → candidate |
| --- | --- | --- |
| Paired case/seed runs | 24 | 30 |
| Returned alternatives per method | 72 | 90 |
| Geometry / displayed-route violations | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 |
| Best feasible requested-item completion | 1.000 → 1.000 | 0.975 → 0.975 |
| Mean distinct fully feasible alternatives | 2.500 → 3.000 | 2.633 → 2.933 |
| Mean matched Door detour | 1.009842 → 1.001634 | 1.033493 → 1.001029 |
| Relative detour reduction | 0.813% | 3.141% |
| Mean minimum Door approach retention | 0.672024 → 1.000000 | 0.730776 → 1.000000 |
| First-returned feasible completion | 0.875 → 1.000 | 0.875 → 0.975 |
| Fixed Door-pair reachability | 1.000 → 1.000 | 1.000 → 1.000 |
| Service-pair reachability | 0.9375 → 0.9375 | 0.975 → 0.975 |
| Lost Door pairs / placed-item regressions | 0 / 0 | 0 / 0 |
| Median optimizer time | 0.785 s → 1.833 s | 0.820 s → 1.600 s |
| Maximum candidate optimizer time | 5.503 s | 6.162 s |
| Original benchmark gate | Failed | Passed |
| Separate application policy | Passed | Passed |

The same restart count is **not equal compute**. Development candidate trials
rise from 160.00 to 530.25 per call, navigation calls from 184.125 to 554.375,
and BFS expansions from 273,859.79 to 704,276.75. Holdout trials rise from
230.63 to 644.33 and BFS expansions from 394,944.73 to 826,263.23. Candidate
probes stay identical (development 3,312.5; holdout 3,725.6). Candidate lookahead
examines up to four feasible options inside the same 20-trial cap, while the
baseline takes the first feasible option. Median development runtime is 2.337
times the baseline; holdout is approximately 1.951 times. No measured method
call timed out or errored. Runtime excludes worker startup/input transfer and
separate counter-only calls; the 15 s worker wall limit still applies.

Native baseline instrumentation reproduced uninstrumented output exactly for
all 24 development case/seed calls. Actual probes, validation/navigation calls,
candidate trials, cache hits, and BFS queue expansions are retained in raw
reports, rather than inferred from restart count.

## Limits and independent audit

- Holdout completion of 0.975 retains the oversized task's 3/4 placement in both
  methods. The large rejected item is not removed from the denominator.
- Diversity is an aggregate improvement. For actual-03 seeds 2039 and 2041,
  independently distinct feasible alternatives fall from three to two. Do not
  claim three meaningful alternatives for every input or a per-case diversity
  gain. The predeclared diversity guard is aggregate, unlike the per-case/seed
  placed-item nonregression guard.
- Door approach retention measures frozen grid-cell sets. It is not a measured
  Door width, a Door-swing simulation, an accessibility certification, a
  furniture-ergonomics ground truth, or a user preference study.
- Shapely certifies each evaluated square and path segment. A finite grid can
  miss continuous feasible routes and does not prove a continuous global
  shortest path. Existing prediction disconnections are disclosed rather than
  attributed to furniture placement.
- Three seeds reuse the same task geometry. These convenience fixtures support
  regression checking, not population confidence intervals or general real-home
  performance estimates. Recognition weights and the prior CNN evaluation are
  unchanged by this study.

`tests/test_arrangement_protocol.py` and `tests/test_arrangement_results.py`
independently check frozen data/source hashes, known invalid geometry and locks,
interchangeable-copy matching, original disconnected-task exclusions, every
case/seed and request denominator, raw/oracle/summary hash bindings, actual
aggregate arithmetic, original and adaptive decisions, and selection chronology.
The actual result was **9 passed, 0 skipped** after both partitions completed.
These tests read existing measured outputs; they do not rerun either optimizer.

```powershell
.venv\Scripts\python.exe -m pytest -q tests/test_arrangement_protocol.py tests/test_arrangement_results.py
```

The raw method reports, independent oracle outputs, paired summaries, original
and application decisions, selection, cases, and protocol are preserved under
`docs/arrangement_improvement/`. Reproduction must use a new output directory;
the measurement tools refuse to overwrite frozen results.
