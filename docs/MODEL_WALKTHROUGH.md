# Understand one floorplan from input to useful output

Follow one real sample before memorizing model names. The inspected input is
`dist/data/floorplan/cubicasa_01.png`. Its actual execution is recorded in
[model_inspection.json](model_inspection.json). See
[MODEL_ANALYSIS.md](MODEL_ANALYSIS.md) for the detailed architecture and timings.

```text
Floorplan image
  -> RGB resize and normalization
  -> pretrained CubiCasa hourglass CNN
  -> room mask + icon mask
  -> predicted room/wall/door/window/fixture polygons
  -> user reviews geometry and supplies a measured scale
  -> browser searches furniture positions and checks routes
  -> editable 2D/3D layout, saved record and exported result
```

The first prediction labels pixels. The later arrangement searches positions
under constraints. They can fail for different reasons.

## Step 1. Say what the model is supposed to do

**Task:** find rooms and architectural-feature regions in a floorplan image
so the furniture planner has geometry to work with.

**Why this model:** CubiCasa's output classes already cover the relevant rooms,
walls, doors, windows and fixtures. We execute the authors' source and official
pretrained checkpoint without training a new network. Task fit is the selection
reason; we have not shown that this architecture beats every alternative.

**Check:** the model receives an image, not furniture sizes or the request
"put the desk near the window."

## Step 2. Prepare the numbers the network expects

The original sample is **2319 x 1555 px**. Keeping aspect ratio with the
768-pixel limit produces **768 x 515 px**. RGB pixels become the float tensor
`[1, 3, 515, 768]`: one image, three colors, height, width.

Normalize with `2 * value / 255 - 1`. A value of 0 becomes -1; 255 becomes 1.
This actual resized sample ranged from -0.639216 to 1.0. The allowed numeric
range and the values present in one image are different facts.

**Read:** `predict_masks()` in
[`floorplan_backend/inference.py`](../floorplan_backend/inference.py).

**Check:** a pixel resize does not reveal the width of the room in meters.

## Step 3. Follow the hourglass in two parts

1. **Reduce the grid:** convolutions and pooling process progressively smaller
   feature maps. This run reached `[1, 512, 8, 12]`.
2. **Recover the grid:** upsampling combines deep features with larger-grid
   features kept from shallower levels. They are added after size alignment,
   not concatenated. This combines context and location.

A residual block similarly adds a learned path to a skip path. An internal
feature-map name or shape does not prove a human-interpretable meaning such
as "door". Explicit class scores appear at the output head.

The loaded model has **17,354,456 parameters**, counted directly. Its checkpoint
file size is not a parameter count.

**Read:** `Residual.forward()`, `hg_furukawa_original.forward()` and
`_upsample_add()` in the [pinned source](../floorplan_backend/vendor/CubiCasa5k/floortrans/models/hg_furukawa_original.py).

**Check:** why keep a larger-grid skip feature when the deepest features use
a much smaller grid?

## Step 4. Interpret 44 channels correctly

| Channels | Meaning | Current use |
|---|---|---|
| First 21 | Junction heatmaps | Emitted, but unused by our exporter |
| Next 12 | Room-class scores | Produce the room-class mask |
| Last 11 | Icon-class scores, including door/window | Produce the icon-class mask |

The junction channels already pass through sigmoid. Room and icon outputs
are raw logits; negatives and values greater than one are normal. A separate
softmax over each semantic group precedes pixel-wise class selection.

The actual raw output was `[1, 44, 516, 768]`, one row taller than the input.
Pooling and upsampling can cause this. The decoder explicitly resizes logits
to the original **1555 x 2319** grid before choosing labels.

**Check:** 44 channels do not mean 44 objects, and they are not all probabilities.

## Step 5. Turn pixel labels into editable boundaries

A mask is a grid of class labels. The exporter follows connected contours,
keeps interior holes, simplifies boundaries, and discards very small regions.
Coordinates stay in original-image pixels. Railings join the wall group;
non-door/window icon classes become fixed fixtures.

This sample produced **16 room components**. That is not proof of 16 physical
rooms: one room can split into several predictions. Thin walls or small doors
can disappear. Because junction outputs are unused, this is a semantic-contour
exporter rather than the authors' complete vector-reconstruction pipeline.

**Read:** `polygons_from_mask()` and `build_sample()` in
[`inference.py`](../floorplan_backend/inference.py).

**Check:** why must a person inspect the overlay before trusting collision
checks based on it?

## Step 6. Supply what the image did not tell us

The user marks two points and enters a known real length. For example,
300 pixels representing 3 meters gives 100 pixels per meter; a 1.2-meter desk
then becomes 120 pixels wide. This example explains the calculation; it is
not a measured dimension of the sample house.

The user also reviews rooms, fixed fixtures and door clearance. A predicted
opening does not describe the full swing of a door. Average softmax values
are not calibrated guarantees of correct geometry.

**Check:** a plausible-looking arrangement can be physically wrong when the
calibration is wrong.

## Step 7. Arrange furniture with application code

The browser uses reviewed geometry, scale, furniture dimensions, rooms,
rotation permissions, locks and preferences. It searches positions and
rejects candidates violating hard geometry or walking access. A bounded
search can return fewer than three distinct arrangements without proving
that no other arrangement exists.

`dist/optimizer.js` implements these checks and heuristic scores. CubiCasa
does not choose sofa positions or predict layout scores. The supported English
phrase parser is explicit grammar, not an LLM/VLM.

**Check:** collision-free furniture does not establish correct segmentation
or a person's preferred interior design.

## Step 8. Evaluate the model separately from the app

Compare predicted masks with original SVG annotations rasterized into the
same label system. For Door, for example:

```text
IoU = correctly predicted Door pixels
      / pixels labeled Door by either prediction or ground truth
```

Keep per-class results: Empty dominates icon pixel counts, so overall pixel
accuracy can hide missed doors. A class absent in both masks is undefined,
not automatically perfect. The original three-image demonstration remains
small. The completed expanded evaluation uses 20 official validation images
to compare 768/1024-pixel settings, then 20 separate official test images for
the frozen selected 768 setting. The higher resolution did not improve the
development selection score, so the checkpoint and application default were
not changed. This is a setting comparison, not newly trained weights.

The separate holdout measured room mIoU 0.612536 and icon mIoU 0.588418.
Door IoU was 0.523384 despite icon pixel accuracy of 0.977665. The contrast
shows why checking doors matters more than quoting only background-dominated
accuracy. These values come from the completed reports, not the one-input
tensor inspection. The original three-image demonstration remains separate.

The model inspection verifies shapes/ranges/checkpoint execution, not accuracy.
The layout oracle verifies geometry/routes, not CNN accuracy. Human preference
requires a separate assessment.

## Reproduce the inspection

After preparing the local official checkpoint and sample:

```bash
python -m floorplan_backend.inspect_model
```

The script observes 27 selected modules, checks the 44-channel contract,
removes hooks, repeats inference three times, and writes actual evidence to
`docs/model_inspection.json`. It downloads nothing. Timing scopes are separate;
these observations are not browser latency or a cross-machine speed comparison.

These notes support understanding and source review. The team prepares and
understands its own course presentation; no slide deck is generated here.

Open [ModelAnalysis.html](../ModelAnalysis.html) to work through six interactive
stages and real evaluation comparisons without installing dependencies. It
shows recorded results; it does not run the CNN in your browser.
