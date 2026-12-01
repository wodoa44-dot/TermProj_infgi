/*
 * Geometry regression checks for the browser floor-plan editor.
 * Run with Node.js: node tests/test_geometry.cjs
 * The application definitions run in an isolated context without UI bootstrap.
 */
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const applicationPath = path.join(__dirname, "..", "dist", "app.js");
const applicationSource = fs.readFileSync(applicationPath, "utf8");
const bootstrapPosition = applicationSource.lastIndexOf("initializeEvents();");
assert(bootstrapPosition > 0, "The UI bootstrap boundary must be present.");

const geometryChecks = `
  // Furniture dimensions are in meters; corners and model geometry are pixels.
  floorState.pixelsPerMeter = 100;
  assert.deepEqual(
    furnitureCorners({ widthM: 2, depthM: 1, x: 300, y: 300, rotation: 0 }),
    [[200, 250], [400, 250], [400, 350], [200, 350]]
  );
  const rotated = furnitureCorners({ widthM: 2, depthM: 1, x: 300, y: 300, rotation: 90 });
  assert(Math.abs(rotated[0][0] - 350) < 1e-8 && Math.abs(rotated[0][1] - 200) < 1e-8);

  // A connected wall can surround a room hole. Its interior is not wall area.
  const wallWithRoomHole = {
    polygon: [[0, 0], [1000, 0], [1000, 1000], [0, 1000]],
    holes: [[[100, 100], [900, 100], [900, 900], [100, 900]]]
  };
  assert.equal(shapeOverlapsFeature([[200, 200], [300, 200], [300, 300], [200, 300]], wallWithRoomHole), false);
  assert.equal(shapeOverlapsFeature([[50, 200], [150, 200], [150, 300], [50, 300]], wallWithRoomHole), true);
  assert.equal(shapeOverlapsFeature([[20, 20], [40, 20], [40, 40], [20, 40]], wallWithRoomHole), true);
  assert.equal(pointInFeature([200, 200], wallWithRoomHole), false);
  assert.equal(pointInFeature([20, 20], wallWithRoomHole), true);

  // SVG paths must retain both contours for even-odd hole rendering.
  assert.equal(featurePath(wallWithRoomHole).split("M").length, 3);

  // Furniture overlap includes containment and contact, but not separated items.
  const square = [[0, 0], [2, 0], [2, 2], [0, 2]];
  assert.equal(polygonsOverlap(square, [[1, 1], [3, 1], [3, 3], [1, 3]]), true);
  assert.equal(polygonsOverlap(square, [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]]), true);
  assert.equal(polygonsOverlap(square, [[2, 0], [3, 0], [3, 1], [2, 1]]), true);
  assert.equal(polygonsOverlap(square, [[3, 3], [4, 3], [4, 4], [3, 4]]), false);

  // A footprint inside a room may cross a door without overlapping its walls.
  floorState.plan = {
    rooms: [{ polygon: [[100, 100], [900, 100], [900, 900], [100, 900]] }],
    walls: [wallWithRoomHole],
    doors: [{ polygon: [[280, 250], [320, 250], [320, 350], [280, 350]] }],
    imageSize: { width: 1000, height: 1000 }
  };
  floorState.furniture = [{ id: "desk", label: "Desk", widthM: 2, depthM: 1, x: 300, y: 300, rotation: 0 }];
  const placementWarnings = computePlacementWarnings();
  assert(placementWarnings.some((warning) => warning.message.includes("door opening")));
  assert(!placementWarnings.some((warning) => warning.message.includes("detected wall")));
  assert(!placementWarnings.some((warning) => warning.message.includes("outside")));

  console.log("Geometry checks passed: rotation, polygon holes, wall and door collision, overlap, containment.");
`;

vm.runInNewContext(applicationSource.slice(0, bootstrapPosition) + geometryChecks, {
  assert,
  console,
  localStorage: { getItem: () => null },
  document: {},
  setTimeout,
  clearTimeout
}, { timeout: 3000 });
