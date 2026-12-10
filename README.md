# Room Planner

EF2039 AI Model to User Application. The final application uses actual
CubiCasa5K / HAWPv3 model predictions, refined wall graphs and constrained
furniture search.

## Open the completed application

**[Open Room Planner](https://wodoa44-dot.github.io/TermProj_infgi/)**
**[Read the step-by-step user guide](USER_GUIDE.md)**

Or clone this repository and open `RoomPlannerGraph.html` directly. Its example
images, neural predictions, browser libraries and furniture search are embedded.
No installation, ChatGPT account, API key or additional runtime download is
needed for the bundled examples. The left settings panel scrolls independently
on desktop. New-image neural analysis requires the optional prepared service.

1. Select a floorplan and review detected boundaries.
2. Mark a known length to set the real scale.
3. Add furniture and edit dimensions, room assignment, rotation, locks and
   front-use space. Review real door hinges and opening sweeps when known.
4. Select **Suggest layouts**, inspect alternatives, then **Preview layout**.
5. Select **Apply to my layout**. Inspect walking routes, orbit the 3D view,
   save locally, or export/restore JSON and export 2D SVG.

For a quick demonstration, expand **Try the recorded comparison setup**, click
**Load four paired-test requests**, and generate layouts. Its 10 m image width
is explicitly assumed for comparison. Replace it with a real measurement.

## Model and measured evidence

| Resource | What it contains |
| --- | --- |
| [Layout comparison](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraphComparison.html) | Same requests, geometry controls and seeds |
| [Wall graph evaluation](https://wodoa44-dot.github.io/TermProj_infgi/WallGraphIntegration.html) | Refined junctions used in actual connected graph reconstruction |
| [Junction evaluation](https://wodoa44-dot.github.io/TermProj_infgi/WallPointRefinement.html) | Preserved walls and measured junction heatmap improvement |
| [Model ablation](https://wodoa44-dot.github.io/TermProj_infgi/ModelAblation.html) | CNN-only, HAWP-only and combined-model controls |
| [Model analysis](https://wodoa44-dot.github.io/TermProj_infgi/ModelAnalysis.html) | Inputs, output channels and inference walkthrough |
| [Model/data provenance](floorplan_backend/README.md) | Source, official weight URLs, data and licenses |

On the three reused drawings and three fixed seeds, the final graph-driven
planner returned 27/27 four-item layouts. Checks against the common updated
predicted geometry improved from 18/27 to 27/27. Both methods passed checks
against their own supplied geometry. Mean recorded search time changed from
1.90 s to 3.71 s. These are bounded known-case integration results, not a claim
of general superiority. [Protocol, raw results and reproduction](docs/graph_planner_integration/RUNNING.md).

Sample neural outputs are precomputed. Furniture search runs in the browser.
The search checks walls, doors, fixtures, exterior, furniture collisions and
configured front-use access. It may find fewer than three distinct layouts.
Scores are explicit heuristics. Scale, detected geometry, door hinges and
front-use dimensions require review. 3D furniture heights are illustrative.
Finite grid checks do not establish physical accessibility or a global optimum.

Supported text requests use an explicit English parser, for example
`desk near window; bed in bedroom; keep 0.6 m walkway`. Unsupported clauses are
reported. This parser is not an LLM/VLM.

## Repository guide

| Path | Purpose |
| --- | --- |
| `RoomPlannerGraph.html` | Current portable application |
| `dist/` | Editable browser implementation, data and bundled libraries |
| `floorplan_backend/` | Neural inference, training and evaluation code |
| `assets/` | Redistributed learned weights and weight manifests |
| `scripts/` | Reproducible experiments, packaging and validators |
| `tests/` | Model, geometry, navigation, API and UI contract tests |
| `docs/` | Frozen protocols, actual results, limitations and setup instructions |
| `USER_GUIDE.md` | Practical app instructions |

Earlier model controls and exact baseline snapshots remain available.
[Published pages, retired viewers and full research reproduction](docs/PUBLICATION.md)
explains which files remain and how to recover older pages from Git history.
The current project contains Room Planner only. Prior dog-project work remains
in Git history.

## Development and reproduction

Browser geometry tests need Node.js. DOM integration tests additionally use the
locked developer-only dependency:

```bash
npm ci --ignore-scripts
npm run check
npm test
```

Frozen research audits and optional new-image model-service setup use the
[pinned complete research checkout](docs/PUBLICATION.md#reproduce-the-complete-historical-research-environment).
Some historical protocols deliberately hash old viewer files. Their source,
measured results and protocols are preserved without rewriting those claims.
Follow that checkout's `docs/graph_planner_integration/RUNNING.md` for actual
graph inference, official checkpoint acquisition and Python/GPU reproduction.
No public neural-inference server is provisioned here.

Historical builders remain for reproducibility and can regenerate retired pages.
Keep their experimental outputs in the separate research checkout. The current
publication's canonical entry is `RoomPlannerGraph.html`.

## Attribution and course submission

The repository retains public source, requirements, meaningful commit history,
actual evaluation records and reproducibility instructions. Code, comments and
application UI are English. Presentation files and private model-study notes
are not added to this repository.

CubiCasa data: CC BY-NC-SA 4.0. CubiCasa source/model repository: CC BY-NC 4.0.
Keep the noncommercial/share-alike conditions and bundled dependency notices.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for exact attributions.
