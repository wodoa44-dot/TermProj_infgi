# Model-to-application framework

Open [Framework.html](https://wodoa44-dot.github.io/TermProj_infgi/Framework.html)
for the self-contained expandable diagram. The source map below distinguishes
the pretrained neural model, user-reviewed assumptions and explicit search.

The latest [short-wall graph refinement](CENTERLINE_IMPROVEMENT.md) reuses the
same neural outputs and adds a truth-free local endpoint/branch acceptance
budget. It preserves the previous junction scores on all twenty fixed test
images and slightly improves mean centerline F1, with one image declining and
a confidence interval spanning zero. The independent HTML is
[FragmentComparison.html](https://wodoa44-dot.github.io/TermProj_infgi/FragmentComparison.html).
Candidate geometry remains inspection-only under the original release gates.

The optional [line-structure framework, failure diagnosis and HAWP-only comparison](https://wodoa44-dot.github.io/TermProj_infgi/TopologyComparison.html)
adds a second actual pretrained HAWPv3 branch and activates the existing
CubiCasa Wall-junction/opening-endpoint outputs. Its candidate Wall masks did
not pass the recorded gates. The app exposes their evidence for inspection
while retaining established geometry; room-function recommendation is deferred.

```mermaid
flowchart TD
  A[Floorplan RGB image] --> B[CubiCasa5K official source and pretrained checkpoint]
  B --> C[44 channels: junction, room and icon outputs]
  A --> HAWP[Optional pretrained HAWPv3 line model]
  C --> PTS[13 Wall junction and 4 opening endpoint maps]
  PTS --> FUS[Typed points, retained contours and line-direction agreement]
  HAWP --> FUS
  HAWP --> CONTROL[Independent generic-line control without CubiCasa]
  FUS --> VEC[Retained contour widths, protected junctions and bounded local repairs]
  VEC --> FRAG[Short-fragment review and predicted endpoint/branch budget]
  FRAG --> GATE[Independent SVG release gates]
  C --> D[Semantic masks and cleaned polygons]
  P[Embedded real sample predictions] --> D
  D --> E[Review scale, geometry, room labels and Door operation]
  GATE --> E
  M[Manual measured room and corrections] --> E
  E --> F[Room-Door approach graph and metric boundary/window anchors]
  U[Furniture sizes, copies, room choices, fronts, locks and parsed preferences] --> G
  F --> G[Architectural candidates plus uniform fallback]
  G --> H[Hard footprint, swing and front-zone checks]
  H --> I[Full-width circulation and final front access]
  I --> J[Rank and match distinct layouts]
  J --> K[2D, interactive projected 3D, routes, save and export]
  J --> O[Independent offline GEOS and analytic-sector evaluation]
```

| Stage | Actual source | Input and output |
| --- | --- | --- |
| Source and pretrained weights | `floorplan_backend/README.md`, `scripts/prepare_inference.py` | Pinned upstream CubiCasa5K source and official checkpoint, license, download URL and SHA256. |
| Neural inference | `floorplan_backend/inference.py`, `floorplan_backend/recognition_service.py` | Normalized RGB `[1,3,H,W]` to 21 junction, 12 room and 11 icon channels. The baseline semantic exporter leaves geometric heatmaps unused; the optional structural branch captures 13 Wall and four opening maps. The accepted recognition profile reuses the same CNN with fixed decoding. |
| Optional structure and independent control | `floorplan_backend/topology_decoder.py`, `floorplan_backend/hawp_only.py`, `floorplan_backend/topology_service.py` | Retained semantic contours, original HAWP endpoints and bounded local edits. HAWP-only reads no CubiCasa values and remains a generic-line control. Source-bound release gates keep rejected geometry inspection-only. |
| Vector geometry | `floorplan_backend/geometry_cleanup.py` | Semantic contours and holes in original-image pixels. No physical scale or hinge prediction. |
| Embedded sample path | `dist/data/floorplans.json`, `scripts/build_standalone.py` | Three actual precomputed model predictions and their images embedded in HTML. New-image CNN inference uses the optional Python service. |
| Review and editing | `dist/app.js`, `dist/planner-ui.js`, `dist/operation-ui.js` | Known-length calibration, corrected geometry, Door hinge/tip/sweep and furniture-front dimensions. Stable UI Door IDs do not change source polygons. |
| Floorplan representation | `dist/floorplan-method.js`, `dist/optimizer.js` | Semantic room labels/areas, Door approach membership, entry/reference and wall/window anchors. The displayed graph projects the navigation terminals; it is not a GNN. |
| Structured requirements | `dist/optimizer.js` | Explicit English grammar to room, placement and walkway rules, with unsupported clauses shown. No LLM/VLM is present. |
| Operation and hard constraints | `dist/usage-geometry.js`, `dist/optimizer.js` | Conservative swept reserve, open-leaf obstacle, clear front rectangle and unchanged footprint/lock checks. |
| Search and certification | `dist/optimizer.js` | Seeded multi-start candidate search, full-width walking graphs, final target 0.10 m access and copy-matched alternatives. |
| Evaluation | `scripts/compare_operation_space.cjs`, `scripts/operation_oracle.py`, `scripts/evaluate_operation_space.py` | Frozen physical inputs and timed three-arm outputs; independent GEOS/analytic geometry, routes, omissions and actual measured aggregates. |
| User-facing output | `RoomPlanner.html`, `OperationSpaceComparison.html`, `Framework.html` | Account-free, API-free browser artifacts with embedded runtime assets. |

The neural contributions are floorplan semantics/typed-junction prediction and
the optional independently pretrained HAWP line branch. Their source and weights
are verified. Candidate reconstructed walls failed the current release gates,
so the established geometry remains active. Architectural candidate generation and furniture placement are explicit
application methods. Model ground-truth metrics and layout-operation metrics
are evaluated separately; a better layout score is not improved model accuracy.
See [operation method and results](OPERATION_SPACE_IMPROVEMENT.md),
[model analysis](MODEL_ANALYSIS.md) and [licenses](../THIRD_PARTY_NOTICES.md).
