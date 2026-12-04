# Room Planner development and learning pipeline

The final application is `RoomPlanner.html`, also served by GitHub Pages.
Developers reproduce the model from source and official pretrained weights;
application users open the HTML without installing the developer environment.
These are different workflows. New-image neural analysis currently requires
the optional Python service. Sample neural predictions and furniture search
already run without that service.

## Development stages

The exit checks below are project decisions, not additional course rules.
Complete each stage with an input/output example, an explanation of the
important code, an actual check and its limitations, and a meaningful commit.

| Stage | Goal and tasks | Evidence and exit check | Course rubric |
| --- | --- | --- | --- |
| 1. Problem, data and model | Define the user workflow. Record source, weights, data rights and why CubiCasa fits floorplan parsing. Separate model predictions from placement rules. | A pipeline diagram, model-selection rationale and data/source links. | Idea and model selection: 5 points |
| 2. Environment | Reproduce source-based inference with official weights. Record versions, setup commands and weight hashes. Investigate browser inference before promising it. | One real-image inference reproduced from the documented environment. Browser conversion remains unverified until tested. | Environment construction: 2 points |
| 3. Model analysis | Explain image normalization, tensor shapes, network outputs and polygon extraction. Compare predictions with original annotations. Separate development examples from final evaluation examples. | Input/prediction/ground-truth comparisons, measured metrics and error cases. Current metrics cover only three official test images. | Model analysis: 5 points |
| 4. Geometry and requests | Show every constraint region. Let users correct geometry, calibrate scale and specify furniture dimensions, room, rotation, preference and position locks. | A user can identify an obstacle and supply measured dimensions. A lock must survive save/load and arrangement changes. | Development: part of 10 points |
| 5. Placement | Preserve locked positions, enforce containment and collisions, and verify walking clearance. Compare distinct arrangements and explain unplaced requests. | Independent geometry checks and targeted regression cases. A bounded-search failure is never described as proof that no arrangement exists. | Development: part of 10 points |
| 6. HTML and distribution | Integrate editing, alternatives, 2D/3D views and portable exports. Package dependencies locally and verify another browser. Document code, data, weights and environments publicly. | Runnable HTML, reproducible checks and an honest list of external-service requirements. | Distribution and reproducibility: 3 points |
| 7. Demonstration | Demonstrate the complete workflow on actual examples. Explain model and application limitations, record actual work and prepare a short demo. | Actual screenshots/video/GIF and a team-authored English presentation. | Advertisement and presentation: 5 points |

Development's 10 points cover the implemented application and genuine
collaboration/Git management across stages; the repeated entries above do not
add extra points. All repository code, comments, UI and submission materials
are English. Use meaningful variable names and program/block comments.
Keep source and license notices and record actual contributors; account or
commit counts do not establish separate human contributions.

The team writes its own course presentation. No slides are generated here.
Use the required filename `EF2039_Proj01_<YourID>_<Name>.pptx`. The course states
that an LLM-generated presentation results in zero assignment points.

## Application pipeline

```mermaid
flowchart TD
    A[Floorplan image] --> B[RGB normalization and resizing]
    B --> C[Official pretrained CubiCasa model]
    C --> D[Room and icon masks]
    D --> E[Polygons in original image coordinates]
    E --> F[User review and measured scale]
    F --> G[Furniture dimensions, preferences and locks]
    G --> H[Constraint-based placement search]
    H --> I[Containment, collision and route checks]
    I --> J[Compare arrangements in 2D and projected 3D]
    J --> K[Save, restore and export]
    J -->|Change requests| G
    J -->|Correct geometry| F
```

The neural model parses the floorplan. It does not predict furniture layouts.
The browser optimizer uses predicted or manually corrected geometry and the
user's scale. Its constraints cannot compensate for an incorrectly detected
wall or an incorrect physical measurement.

## Current increment and remaining work

This increment focuses on visible window/fixed-fixture overlays and furniture
position locks with targeted checks. It does not change the checkpoint,
claim improved segmentation accuracy, or add browser neural inference.

Next milestones remain expanded model evaluation, editable polygon vertices,
general undo/redo, furniture-specific front access, more informative common
layout scores, responsive/cancellable search, and project-state HTML export.
These are planned features, not completed functionality.

For actual measurements and commands, see [delivery validation](DELIVERY_VALIDATION.md),
[model analysis](MODEL_ANALYSIS.md) and [independent layout validation](LAYOUT_VALIDATION.md).
