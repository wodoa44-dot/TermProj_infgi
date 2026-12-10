# Published pages and historical reproduction

## Current entry points

Open [the completed planner](../RoomPlannerGraph.html) or the repository's GitHub
Pages root. The root now selects the graph-driven release. See
[the user guide](../USER_GUIDE.md) for actual controls and limitations.

| Page | Purpose |
| --- | --- |
| `RoomPlannerGraph.html` | Current self-contained interactive application |
| `RoomPlannerGraphComparison.html` | Fixed before/after furniture-layout evidence |
| `WallGraphIntegration.html` | Final wall-graph restoration evidence |
| `WallPointRefinement.html` | Wall and junction heatmap evaluation |
| `ModelAblation.html` | Retained CNN / HAWP / fusion comparisons |
| `ModelAnalysis.html` | Model input/output analysis |

## Retained references

`RoomPlannerPretrained.html`, `RoomPlannerLearned.html`, `RoomPlannerAdapted.html`
and `RoomPlannerAdaptation.html` retain the requested untrained/trained controls.
`RoomPlanner.html` retains the earlier structural reference used by its integration
tests. `RoomPlannerBaseline.html` and `RoomPlannerBeforeStructure.html` are exact
historical snapshots checked by frozen hashes. They are not alternative defaults.
Their historical navigation and original bytes remain unchanged.

The source, weights, datasets already redistributed in Git, raw measurements,
frozen protocols, builders and tests remain. No evaluation values, model inputs,
application scripts, geometry constraints or trained weights changed in this cleanup.
Only the current app footer changed. Its complete inline script/data payloads are
byte-identical to the previous release.

## Retired generated viewers

The following superseded standalone viewers and duplicate launcher were removed
from the current tree. Their original source remains in commit `d47bc922d665f3df2b9269ff9ddf20a0f82d9873`.
These are historical source links, not hosted interactive pages.

| Removed file | Recoverable original |
| --- | --- |
| `ArrangementComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/ArrangementComparison.html) |
| `ConservativeComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/ConservativeComparison.html) |
| `Fieldwork.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/Fieldwork.html) |
| `FragmentComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/FragmentComparison.html) |
| `Framework.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/Framework.html) |
| `FurnitureAccessComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/FurnitureAccessComparison.html) |
| `JunctionRepair.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/JunctionRepair.html) |
| `OperationSpaceComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/OperationSpaceComparison.html) |
| `RecognitionComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RecognitionComparison.html) |
| `RoomPlannerBeforeAccess.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RoomPlannerBeforeAccess.html) |
| `RoomPlannerBeforeArrangement.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RoomPlannerBeforeArrangement.html) |
| `RoomPlannerBeforeOperation.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RoomPlannerBeforeOperation.html) |
| `RoomPlannerTraining.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RoomPlannerTraining.html) |
| `RotationComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/RotationComparison.html) |
| `StructureComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/StructureComparison.html) |
| `TopologyComparison.html` | [Pinned source](https://github.com/wodoa44-dot/TermProj_infgi/blob/d47bc922d665f3df2b9269ff9ddf20a0f82d9873/TopologyComparison.html) |

## Reproduce the complete historical research environment

Some frozen experimental protocols hash the entire historical repository,
including earlier HTML viewers. Do not edit those protocols or regenerate their
reported measurements to make publication cleanup look like a model change.
Use the pinned complete revision for those audits, model-service setup and
historical viewer builds:

```bash
git clone https://github.com/wodoa44-dot/TermProj_infgi.git room-planner-research
cd room-planner-research
git checkout --detach d47bc922d665f3df2b9269ff9ddf20a0f82d9873
```

Then follow that revision's README and `docs/graph_planner_integration/RUNNING.md`.
It contains the same model and graph-planner implementation as this publication.
This separate checkout leaves the cleaned application directory unchanged.
Existing checkpoints can be reused through the documented prepared environment.
New-image neural inference still requires those official checkpoints and the
optional Python service. Opening the current HTML requires none of that setup.

To restore one retired viewer locally, run this from a full clone:

```bash
git restore --source=d47bc922d665f3df2b9269ff9ddf20a0f82d9873 --worktree -- ArrangementComparison.html
```

The original pretrained reference also remains under the existing
`pretrained-baseline-v1` tag. Git history and tags were not rewritten.

Legacy frozen snapshots contain historical links. Open them from the pinned
complete checkout when following those links. Use the current planner footer
and the table above for current published navigation.
