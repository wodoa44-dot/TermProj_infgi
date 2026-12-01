# Fieldwork: Find My Dog & Room Planner

Two working **AI Model to User Application** prototypes for EF2039 Term Project 01. Both execute an existing neural network from its source architecture and official pretrained weights. The application, source comments, and documentation are in English.

| Application | Model input and output | Useful application output |
|---|---|---|
| **Find My Dog** | A dog photograph becomes a 512-dimensional ResNet18 embedding. Cosine similarity ranks a labeled photo gallery. | A ranked candidate gallery, side-by-side comparison, and a shortlist saved on the user's device. |
| **Room Planner** | A floorplan image becomes semantic room, wall, door, window, and fixture regions with CubiCasa5K's pretrained hourglass CNN. | A measured, interactive furniture layout with move/rotate controls, overlap checks, save/load, and JSON export. |

The current models are **computer-vision CNN baselines**, not generative vision-language models. No new model training or fine-tuning is claimed. Model inference, evaluation against real annotations, and downstream application logic are separated in the source.

## Try the applications

The supplied private review site uses **real precomputed model results** for 12 dog query photographs and three floorplans. It supports candidate comparison, shortlists, scale calibration, furniture editing, collision warnings, and layout export. New-image inference runs through the local Python server below; a static host cannot execute these PyTorch models. The UI explicitly labels precomputed and live results.

- Application routes: `/#dog` and `/#floor`.
- Public source repository: <https://github.com/wodoa44-dot/TermProj_infgi>.
- The hosted review link is provided separately to the project owner. This repository does not change the site's sharing permissions.

## Quick start

The tested environment is **Python 3.12 on Linux, CPU only**, with the exact packages in [requirements.txt](requirements.txt). A GPU, paid API key, or external inference account is not needed. Node.js is optional and is used only for frontend syntax/geometry checks.

### 1. Clone and create an environment

```bash
git clone https://github.com/wodoa44-dot/TermProj_infgi.git
cd TermProj_infgi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, use Python 3.12 and activate with `.venv\Scripts\Activate.ps1` in PowerShell. The checked-in PyTorch pins target CPU wheels; the fully verified runtime for this submission is Linux. For WSL2, use the Linux commands above.

### 2. Download official assets and prepare the gallery and sample predictions

```bash
python scripts/prepare_all.py
```

This command downloads both official checkpoints and selected real dataset examples, runs inference, evaluates predictions, and copies the generated web assets into `dist/data/`. The initial model/data download is approximately **335 MB**, in addition to Python dependencies. Cache files and weights are excluded from Git. Downloads use documented original sources and verify model/data checksums recorded by the backends. External hosting availability can affect setup time.

The CubiCasa dataset archive is approximately 5.47 GB, but the downloader uses HTTP range requests to fetch the three selected image/annotation pairs. It fails explicitly if the host stops supporting partial downloads; it does not silently download the full archive.

To prepare just one application:

```bash
python scripts/prepare_all.py --only dog
python scripts/prepare_all.py --only floorplan
```

To rerun inference from existing downloaded assets, add `--skip-download`. To copy already generated real artifacts without new inference, use `--export-only`. The latter requires a previous successful preparation run.

### 3. Start the server

```bash
python dev_server.py
```

Open <http://127.0.0.1:3000>. A different port can be selected with `python dev_server.py --port 3001`.

| Endpoint | Request | Response |
|---|---|---|
| `GET /api/health` | None | Model/gallery readiness without triggering downloads. |
| `POST /api/dogs/search` | Multipart `image`, optional `top_k` (1–50). | Distinct candidate identities and cosine similarity scores. |
| `POST /api/floorplan/analyze` | Multipart `image`. | Predicted semantic geometry in the original image's coordinates. |

Uploads are decoded as real images, checked against a **12 MiB / 30-million-pixel** limit, and processed in a temporary directory that is removed after inference. Inference is serialized for predictable CPU use. The server reports missing assets or invalid input rather than substituting fabricated results.

## Using Find My Dog

1. Select one of the 12 reference samples, or upload a clear dog photograph when running the Python server.
2. Choose 5, 10, or 20 candidates and run the search.
3. Open a candidate for a side-by-side comparison. Save useful candidates to the local shortlist.
4. Expand **Model & data** for attribution and limitations, or **Evaluation only** for the labeled sample's known identity.

The supplied gallery contains **226 photographs of 80 labeled dog identities**. Multiple photos of the same identity are collapsed into its highest-scoring candidate. Pixel-identical source images are excluded even if the uploaded file has been renamed. Cosine similarity is a ranking score, **not a probability that two dogs are the same**.

The dataset is a recognition research dataset. It does not contain current missing-dog reports, owner contact details, shelters, or locations, and the app does not invent them. Background, pose, coat, and crop can influence a general ImageNet encoder. A production missing-dog service would need representative field data and explicit unknown-identity evaluation.

## Using Room Planner

1. Select a sample floorplan, or upload and analyze another floorplan on the local server.
2. Inspect the detected room/wall/opening overlay. It is a prediction, so errors may be visible.
3. Select **Mark reference length**, click two points representing a known distance, enter that distance in meters, and click **Apply**.
4. Add furniture, edit width/depth, drag to move, and rotate with the button or `R`. Arrow keys nudge the selected item; `Delete` removes it.
5. Review warnings for wall, door, furniture, or plan-boundary overlaps. Save/load a layout on the current device, or export its JSON.

Furniture placement is user controlled. The model does not automatically design or optimize a furnished room. Geometry checks use the shown predictions and measured scale. Interior holes in wall contours are preserved so usable room interiors are not treated as solid walls. Door warnings test the predicted opening region, not a complete door-swing or accessibility clearance model. Physical dimensions are never guessed from an uncalibrated image.

## Actual measured model results

These are real CPU measurements from **December 1, 2026**, with reproducible selections. They describe small demonstration subsets, not complete benchmarks or deployment accuracy.

| Pipeline | Fixed evaluation | Measured result |
|---|---|---|
| Dog retrieval | 80 distinct queries; 226 gallery photos; 80 identities from the author's published test identities; seed 2026. | **Recall@1: 70/80 = 87.5%**; **Recall@5: 78/80 = 97.5%**. |
| Floorplan rooms | First three entries of the official 400-image test split; original SVG annotations; maximum input side 768 px. | **Aggregate room mIoU: 0.643776**; room pixel accuracy: 0.880643. |
| Floorplan icons | Same three images and original annotation parser. | **Aggregate icon mIoU: 0.604834**; door-class IoU: 0.625563. |

Every dog query has a matching identity in the gallery: this is **closed-set retrieval**. Exact decoded-pixel duplicates are removed. The 12 displayed queries are the first 12 deterministic selections, not a collection of successful examples. Cached rankings contain 20 candidates, while Recall@5 uses only the first five.

Floorplan aggregate mIoU is calculated from the summed confusion matrices, rather than averaging per-image mIoUs. The evaluated outputs are raw semantic masks, not the simplified polygons used by the furniture UI. The three recorded network/semantic-decoding times were 1.174, 1.724, and 1.283 seconds on the development CPU; these omit model loading, contour extraction, and HTTP overhead and will vary on other machines.

Evidence and detailed interpretation:

- [Dog evaluation JSON](dist/data/dog_evaluation.json)
- [Floorplan evaluation JSON](dist/data/floorplan_evaluation.json)
- [Model analysis](docs/MODEL_ANALYSIS.md)
- [Integration validation](docs/VALIDATION.md)
- [Dog backend and provenance](dog_backend/README.md)
- [Floorplan backend and provenance](floorplan_backend/README.md)

## Verification

After preparing both pipelines:

```bash
python -m pytest -q tests/test_api.py
node --check dist/app.js
node tests/test_geometry.cjs
```

The API tests exercise real uploaded-image inference, agreement with cached dog rankings, exact-pixel self-match exclusion, bounded floorplan geometry, asset paths, rejected uploads, candidate limits, and missing-model errors. Tests requiring official model/data assets skip explicitly when those assets are absent; no replacement prediction is generated. Geometry checks cover rotation, wall holes, door intersections, and furniture overlap.

For a static sample-only server after preparation, run `python -m http.server 3000 --directory dist`. Upload previews and manual layout editing can still work there, but **new model predictions require `dev_server.py`**.

## Repository map

| Path | Purpose |
|---|---|
| `dist/` | Buildless HTML, CSS, JavaScript, and measured demo manifests. Sample image assets are reproduced by the preparation script. |
| `server.py`, `dev_server.py` | FastAPI endpoints, upload validation, and local entry point. |
| `dog_backend/` | Official asset acquisition, ResNet18 encoder, gallery selection, cosine retrieval, and evaluation. |
| `floorplan_backend/` | Pinned CubiCasa source, checkpoint acquisition, semantic inference, contour export, and original-SVG evaluation. |
| `scripts/prepare_all.py` | End-to-end preparation and static-asset export. |
| `tests/` | Meaningful integration and geometry checks. |
| `docs/` | Scope, model analysis, validation, and course-relevant decisions. |

The public repository contains application source, small measured JSON artifacts, and provenance. Downloaded weights, archives, local gallery caches, and dataset image copies are regenerated instead of committed to public Git. Preserve the upstream license files when copying model code or redistributing samples.

## Attribution and course submission

Dog images come from **DogFaceNet**, attributed to Guillaume Mougeot and collaborators, under the author record's **CC BY 4.0** declaration. CubiCasa5K dataset images/annotations use **CC BY-NC-SA 4.0** in the official Zenodo record; the upstream model/source repository carries **CC BY-NC 4.0**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for exact source links, weight provenance, license scopes, and retained notices.

Use the actual Git history as the development record and record team members' real contributions. The repository provides source, model analysis, reproducible setup, and demo workflows. The team must prepare its own presentation and follow the course rule against LLM-generated slides. No presentation deck is included.

