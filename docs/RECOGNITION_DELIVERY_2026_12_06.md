# Wall and Door recognition delivery — December 6, 2026

The accepted application uses four inverse-aligned Wall views and an
original-view Door logit adjustment of 0.5, with input limit 768. The official
CubiCasa architecture, pretrained checkpoint and historical inference/evaluation
sources are unchanged. This is inference improvement, not training or fine-tuning.

## Actual paired result

Settings were selected from the recorded 20-image validation grid. Exact cached
development results retain their original source/environment/time provenance;
the conservative selection does not claim another prediction measurement.
The third test uses 20 new official-test images, excluding all 83 previously
inspected identities and image hashes. Every pair shares input/SVG bytes,
preprocessing, checkpoint and metrics; the candidate adds three CNN views.

| Pixel target | Baseline IoU | Candidate IoU | Absolute IoU change | Precision before → after | Recall before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wall | 0.688554 | 0.744911 | +5.6357 percentage points | 0.823732 → 0.852739 | 0.807538 → 0.854883 |
| Door | 0.519400 | 0.532424 | +1.3024 percentage points | 0.766986 → 0.729135 | 0.616715 → 0.663696 |

All six frozen gain/precision/non-target conditions passed. Door precision lost
3.7851 points against a 4-point budget: a narrow margin, not universal reliability.
Paired-image intervals for pooled IoU change were Wall [0.036144, 0.072931] and
Door [0.003689, 0.020679]. Image wins/losses were 18/2 and 15/5, respectively.
The intervals describe this small fixed, quality-balanced subset. Earlier
test outcomes influenced the next protocol, so adaptive investigation is explicit.

Two rejected experiments remain available: the first changed Wall/Door IoU by
−0.5123/+2.0923 points, failing Wall conditions; the second changed them by
+5.0975/+1.5034 points, failing its Door precision limit. Each used its own
paired 20-image test. Comparing their absolute scores across different houses
would not isolate a method effect.

## Actual data and computation

Zenodo range access timed out during fresh acquisition. Fresh original PNG/SVG
members were obtained from the public Kaggle `qmarva/cubicasa5k` version 4 mirror.
Six earlier reference members matched official byte hashes. All downloaded
members have actual SHA256/size/source records, but no full mirror-ZIP checksum
or independent official checksum verification of every fresh member is claimed.
The original CC BY-NC-SA dataset terms and separate model/source notices remain.

Three preselected development inputs were timed serially in alternating arm
order. A single original-view prediction warmed the shared CNN; the complete
candidate path was not separately warmed. Median prediction time was 3.773433 s
for baseline and 18.621441 s for the candidate, ratio 4.934881. Candidate time
includes all four forwards, source/weight binding and semantic decoding. Loading,
ground truth, polygon export, cache I/O and HTTP are excluded. One call per arm
on three inputs is not a general end-to-end latency guarantee.

## Application geometry and preservation

The original three real demo images were processed with the accepted profile.
Original photos, masks and historical evaluation are retained. The earlier
standalone application is `RoomPlannerBaseline.html`; its manifest is
`dist/data/floorplans_baseline.json`. That manifest preserves its actual CRLF
working-copy bytes with a specific Git attribute, so its recorded hash remains
valid across checkouts. New manifests and report JSON use fixed LF bytes.

The subsequent vector-export stage repaired 23 invalid regions to zero across
rooms, walls, doors, windows and fixtures. Eighteen regions split into 24 extra
polygon parts. No whole region was dropped; 13 line fragments were discarded.
No actual coordinates required clipping. Changed parts retain original-region
score provenance instead of invented per-part confidence.

The separate cleanup record binds the original/refreshed manifests and actual
transformation sources. Class-mask PNGs, pixel metrics and model profile did not
change. The collision oracle previously saw 22 invalid regions because windows
are outside its four collision groups; all five groups contained 23.

After cleanup, the independent exact-polygon oracle checked 12 returned layouts
and 167 continuous 0.5 m route corridors with no recorded violations or diagnostic
region repairs. Nine alternatives use the real predicted plans; three use a
labeled synthetic reference. Image width 10 m on actual samples is an assumed
test calibration. These are conditional feasibility checks, not furnished-layout
ground truth, topology accuracy or physical-safety certification.

## Checks completed

- Public-app Python collection: **175 passed, 1 skipped**, 81.12 s. The skipped
  optional dense NPZ evidence-cache oracle has no retained cache; actual model,
  data, metric, paired-bootstrap and API checks ran. A preexisting local-only
  contribution-workflow file was excluded. One FastAPI test-client deprecation
  warning remains; it did not fail a test.
- After the baseline-byte attribute correction, all 13 topology/delivery tests
  passed again, including exact Git snapshot bytes and unchanged mask hashes.
- Real uploaded-image API inference uses the promoted parameters, returns valid
  bounded polygons/holes in original pixels, and does not guess physical scale.
  Missing-weight, malformed/oversized image and stale/rejected-profile cases pass.
- JavaScript geometry, 39 optimizer cases, save/restore and 12 furniture-lock/UI
  workflows passed. The new actual-plan layouts passed the independent oracle.
- Frozen historical model-analysis JSON, HTML and seven Python source identities
  still pass `scripts/verify_model_evidence.py`.
- Native-browser checks observed the actual comparison images, before/after
  toggle, final pooled/P/R tables and the measured cost. Room Planner sample
  switching and new method labels worked. A separate measured 5×4 m test room
  generated three alternatives; 3D rendering and drag-to-orbit worked. Reloading
  the final cleaned HTML showed sample 1 with 20 room, 24 wall and 19 door shapes.

## Files and reproducibility

| Standalone file | Bytes | SHA256 |
| --- | ---: | --- |
| `RoomPlanner.html` | 2306965 | `586574f4ad358a6ab64abed6dea49c93b09577b6e44676d3e4c356e2a9118b4b` |
| `ConservativeComparison.html` | 1189240 | `0a9eb1ee81609cb8693f8a949f3a73da11d8dadf0af9e7b4557a57c85e4d02a3` |
| `RoomPlannerBaseline.html` | 2277133 | `3d2d4afc224ded797dc747dddbca308c9d2d5299cac96e88c0518f16b0472eb2` |

These HTML files embed their runtime scripts/styles/images. Opening them needs
no extra package/asset/model installation, ChatGPT login or API key. Sample CNN
predictions are precomputed; furniture optimization runs in the browser. New
uploaded-image neural segmentation uses the optional local Python service.
No public Python inference server is provisioned.

For optional new-image inference, install the documented platform requirements,
then run `python scripts/prepare_inference.py` and `python dev_server.py`.
Preparation verifies/downloads only the official checkpoint, preserving shipped
geometry. Its existing 208651193-byte checkpoint was SHA256-verified here; a new
cold download/environment installation was not repeated. Explicit baseline mode
is `FIELDWORK_RECOGNITION_MODE=baseline` in the server process environment.

```text
python -m pytest -q --ignore=tests/test_commit_roles.py
node scripts/validate_layouts.cjs docs/conservative_improvement/layouts.json
python scripts/check_refined_layouts.py
python -m floorplan_backend.geometry_cleanup
python scripts/build_standalone.py
```

For the exact fixed-test asset restore and fresh-output-directory experiment
commands, see [CONSERVATIVE_IMPROVEMENT.md](CONSERVATIVE_IMPROVEMENT.md). The
frozen original reports are not overwritten. Docker preparation now uses the
checkpoint-only setup and retains the supplied configuration; Docker was not
available in this session, so no Docker build/runtime validation is claimed.
No presentation slides were created.

Public routes:
[application](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlanner.html),
[paired walkthrough](https://wodoa44-dot.github.io/TermProj_infgi/ConservativeComparison.html),
[baseline](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerBaseline.html).
