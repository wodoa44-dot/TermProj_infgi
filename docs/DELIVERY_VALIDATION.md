# Delivery validation — December 1, 2026

## Baseline and preservation

The clean public `main` checkout started at **1724b88**. Its code, evaluation
protocol and reports were inspected before implementation. Original reports
and README are retained in `docs/baseline_1724b88`; Git history is preserved.
Changes are confined to the authorized TermProj_infgi repository and a
separate ignored checkout of the user's existing review Site.

## Find My Dog checks

Official source/checkpoint downloads and actual CPU inference reproduced
70/80 Recall@1 and 78/80 Recall@5. MobileNetV3, detector crop and the embedded
browser encoder were evaluated on exactly the same 306 real photos. See
`MODEL_VALIDATION_2026_12_01.md` and raw per-query JSON. The smaller HTML model
has lower recall; this is an explicit tradeoff, not an asserted improvement.

The browser was exercised with a real sample and an uploaded original JPEG.
An observed CSS-size distortion in the first browser version was corrected by
drawing the original natural pixel dimensions to a canvas. The final actual
browser CNN recomputation returned a leading cosine score of about 0.936,
consistent with the 0.935859 pure-JS CPU evaluation subject to browser JPEG
decoding differences. It was visibly labeled Browser CNN result, separate
from original precomputed ResNet results. Browser model tests disable fetch
and execute actual bundled weights without external network access.

The public API contract uses downloaded official Swagger documents. Actual
unauthenticated calls returned HTTP 401 for both APIs. No approved key was
provided: successful authenticated notices/photos/indexing remain unverified.
Fixtures and substituted responses are explicitly mock contracts. End-to-end
missing-key requests return actionable 503 responses, not fake candidates.

Actual EasyOCR Korean/English inference was measured separately using a
synthetic text fixture, not a real animal notice. Date and labeled places
were recovered. The phone number was misrecognized; uncertainty and mandatory
human correction are retained. Shared OCR output redacts contacts. See
`POSTER_OCR.md` for exact text, hashes, timing and limitations.

## Room Planner checks

The original official CubiCasa checkpoint was downloaded and its exact SHA
verified. Three actual test images were inferred and compared against original
SVG labels. Prediction/GT masks, confusion matrices and new runtimes are
included, separate from the original Linux report.

The browser generated three distinct feasible arrangements for a user-entered
5 x 4 m rectangle and three furniture requests, displayed component scores,
saved the layout and displayed the interactive 3D cuboids. Measured rectangles
are labeled user supplied; they are not CNN outputs.

Actual model-predicted geometry was also used in bounded search. Independent
Shapely/GEOS checks full rotated footprints and continuous 0.5 m route
corridors. Early vertex-only navigation allowed small boundary incursions;
the final implementation checks full squares and swept edge rectangles in the
room/door polygon union. Final exact diagnostics are in `LAYOUT_VALIDATION.md`
and `layout_oracle.json`. No unresolved route incursion is hidden by the
passing footprint checks. Physical scale for these particular tests is an
explicit width-10 m assumption, not an acquired real-world measurement.

## Runtime and deployment checks

Actual fresh validation used Windows 11, Python 3.14.2, CPU torch 2.11 and
torchvision 0.26, with versions in `requirements-windows.txt`. Original Python
3.12 Linux pins remain in `requirements.txt`. Windows tests needed local
socket permission for the async event loop; they pass after granting that
execution permission. This is an environment condition, not a mocked server.

The single HTML embeds all browser dependencies, samples and small CNN weights.
Its generated size/hash and asset count are in `standalone_build.json`.
Static browser use needs no packages, account or separate model download.
Source URLs and redistribution notices are retained in the HTML credits.

Docker is unavailable on this machine. Dockerfile/Compose are supplied with
explicit model-preparation steps but the image build is **not verified**.
The external static site does not run PyTorch/OCR or hold an APMS key. No
external public Python inference host is provisioned or claimed.

## Final checks and publication

The complete Python suite passed: **38 tests and 9 subtests**, with one
third-party deprecation warning. JavaScript placement checks passed **19**
cases; existing geometry checks and actual offline browser-CNN tests passed.
The self-contained HTML has eight syntactically checked inline scripts and
no external script/CSS dependency.

The public GitHub Pages URL returned HTTP 200 without authentication and its
HTML bytes matched the exact committed Git blob. Windows working-tree CRLF
versus committed LF explains the different local byte count. The final
single-file page was also opened in ordinary Chrome and displayed its actual
sample images, precomputed rankings and new browser/planner controls. Local
interactive checks separately exercised actual browser CNN recomputation,
three layouts, saving and the 3D scene. An additional in-app browser attach
attempt failed; ordinary Chrome successfully verified the published HTML.

The repository main branch contains meaningful incremental implementation
commits. No API key or large model cache is tracked.

## Remaining limits

No authenticated national notice integration or field identity accuracy is
claimed. Unknown-dog tests are a derived research proxy, not an independent
deployment benchmark. No generative VLM/LLM was introduced: requirements use a
documented parser and poster extraction uses OCR/object detection. Geometry
depends on corrected model boundaries and measured scale; door swings and
unrecognized obstacles require manual clearance regions. No furnished-scene
ground truth, accessibility certification, mathematical optimum or proof of
infeasibility is claimed. No course PPT was generated.
