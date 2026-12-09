# Room Planner user guide

[Open the completed app](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraph.html)
· [Before/after comparison](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraphComparison.html)
· [Model-service setup and reproduction](docs/graph_planner_integration/RUNNING.md)

Embedded examples and furniture search run without installation, an account,
an API key or a separate model download. The interface and this guide use English.

## Start with four example requests

1. Open the app. **Sample plan** initially selects **CubiCasa test floorplan 01**.
2. Expand **Try the recorded comparison setup** in the main workspace.
3. Click **Load four paired-test requests**. This loads furniture, front-use
   conditions and an explicitly assumed image width of10m.
4. Scroll **inside the left settings panel** to **Suggest layouts**, then click it.
5. Wait for the search and select **Preview layout** under a suggestion.
6. Select **Apply to my layout** to move your current furniture to that suggestion.
7. Select **View applied layout in 3D**. Drag to orbit and use the wheel to zoom.

The10m example width is a comparison assumption, not a measured building size.
Loading requests and generating suggestions do not automatically apply a layout.

## Set a real scale

1. Choose a sample or upload your floorplan.
2. Under **Set the scale**, select **Mark reference length**.
3. Click the two ends of a length you actually know on the drawing.
4. Enter that length in meters in **Actual length**, then click **Apply**.

Furniture dimensions use meters. The model does not infer a verified physical scale.

## Add and edit furniture

- Use **Add furniture** to add a bed, sofa, table, desk, wardrobe or chair.
- Select an item on the plan or in **Your furniture** to open its properties.
- Edit its label, width, depth, room assignment and placement preference.
- Use **Copies to add** and **Add copies of selected item** for multiple items.
- **Allow rotation and wall alignment** lets the search rotate that item.
- **Lock position and rotation** keeps it fixed during search. Unlock it before
  dragging, nudging or rotating it.
- Drag unlocked furniture to move it; use arrow keys to nudge, R to rotate,
  or Delete to remove it.

Review AI-detected boundaries and obstacles before arranging.

## Configure front-use space

Select a furniture item, enable **Require access at this front**, choose
**Front edge before rotation**, then set **Use-space width (m)** and
**Use-space depth (m)**.

The front rotates with the item. Its space must avoid walls, doors, fixtures
and other furniture and have walking access. Dimensions are user design choices,
not automatically inferred ergonomic requirements.

## Configure door opening space

1. Expand **Review door swings & clearance** in the left settings.
2. Choose a **Door to review**.
3. Set **Opening sweep (degrees)**, **Reserve margin (m)** and **Leaf thickness (m)**.
4. Click **Mark hinge, then closed tip**.
5. Click the physical hinge, then the tip of the CLOSED door leaf on the plan.
6. Inspect the highlighted swing. Use **Apply swing dimensions** after changing
   dimensions, or **Remove reviewed swing** to remove the mark.
7. Choose **Entrance / route reference** when you know the physical entrance.

Positive opening angles are clockwise in image coordinates; negative angles are
anticlockwise. Door polygons alone do not identify hinges. Unreviewed doors keep
their supplied clearance regions; their swing direction remains unknown.

## Compare old and improved walls

Keep the drawing, furniture, dimensions, front-use rules, reviewed swings,
**Walking width (m)**, requirements and **Search seed** identical.

1. Under **Active wall geometry**, choose **Before: existing v2 contour walls**.
2. Set a seed, such as2039, and click **Suggest layouts**.
3. Inspect the layouts and walking paths.
4. Choose **After: refined graph constraints** and generate again with the same seed.

**Control: refined decoder masks only** isolates the graph-strip contribution.
Changing sources preserves furniture and user conditions, but invalidates previous
suggestions. Generate again before comparing current scores.

**Show the connected graph used by this version** controls the explanatory
overlay. Active wall geometry continues to drive collisions and walking checks.

On the [recorded comparison page](https://wodoa44-dot.github.io/TermProj_infgi/RoomPlannerGraphComparison.html),
choose a drawing, seed, objective and obstacle source. **Show selected measurements**
opens the actual recorded JSON; this page displays precomputed comparisons.

## Supported text requests

Under **Requirements (supported English phrases)**, examples are:

- desk near window
- bed in bedroom
- sofa against wall
- table centered
- keep 0.6 m walkway

Separate requests with semicolons. This is a structured parser, not an LLM/VLM.
Unsupported phrases are reported. Check item and room settings when a phrase
does not take effect.

## Correct the supplied geometry

Expand **Draw or correct room geometry**. Create a measured rectangular room,
or mark room, wall, door-clearance, window and fixed-fixture corrections.
Manual corrections are user-supplied geometry. Review them before generating again.

The wall-version selector is available for model plans containing comparison
versions. An uploaded image remains a manual plan until model analysis succeeds.

## Save, restore and export

- **Save layout** stores the current layout in this browser.
- **Load saved** restores the saved layout.
- **Export JSON** creates a portable layout file.
- **Restore exported JSON** loads an exported file.
- **Export 2D SVG** exports the drawing and current layout.

The graph-driven app uses a separate saved-layout key from the previous planner.
Use JSON to share a layout or transfer it between browsers/computers.
Active wall geometry/version, dimensions and reviewed operation spaces are saved.

## Analyze a new image with AI

Embedded examples and manual editing work immediately. New-image neural analysis
requires the optional prepared Python service.

Follow [Model-service setup](docs/graph_planner_integration/RUNNING.md#new-image-model-service).
Expand **Connect a model service**, enter its address and click **Use service**.
Upload an image and click **Analyze uploaded plan**. Review the result, calibrate
a measured length and mark known hinges afterward.

CNN/HAWP inference runs in the connected service. Furniture search runs locally
in your browser.

## Offline use and troubleshooting

Save the raw **RoomPlannerGraph.html** file and open it in a browser for offline
sample use. For the optional offline comparison, also keep
**RoomPlannerGraphComparison.html** in that folder with its original filename.

- **Suggest layouts is disabled:** choose a plan, set its scale and add furniture.
- **Properties are missing:** select furniture on the plan or in the item list.
- **Settings seem stuck:** place the pointer inside the left panel and scroll.
- **Only one/two layouts or none appear:** read the explanation and unplaced
  requests. Check sizes, locks, front-use space, walking width and door swings.
  Bounded search can miss feasible layouts; failure does not prove impossibility.
- **Old suggestions become disabled:** generate again after changing inputs.
- **Detected boundaries are wrong:** correct supplied geometry before using results.
- **A saved layout is missing on another device:** browser storage is local;
  transfer an exported JSON file.
