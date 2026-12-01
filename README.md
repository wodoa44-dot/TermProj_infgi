# Fieldwork: Find My Dog & Room Planner

Two EF2039 **AI Model to User Application** projects. English UI, code and documentation. No ChatGPT account or OpenAI API. No model training or presentation generation is claimed.

## Open and use without installation

- **[Run the GitHub web app](https://wodoa44-dot.github.io/TermProj_infgi/)**.
- **[Fieldwork.html](Fieldwork.html)** is the self-contained application. After cloning, open this one file in a modern browser. Real photos, floorplans, small pretrained CNN, weights and runtime are embedded. No Python, npm, CDN or separate model/data download is needed for browser features.
- `dist/index.html` is the multi-file version, with every dependency in Git. An optional developer preview is `python -m http.server 8080 --directory dist`.

GitHub's blob page displays source; Pages runs HTML. A hosted page naturally transfers its HTML to the browser. No extra downloads means no manual package, checkpoint or dataset setup for the browser application.

| Feature | Standalone HTML / Pages | Optional Python service |
|---|---|---|
| Dog samples | Original measured ResNet18 rankings | Same baseline |
| New dog photograph | Real bundled MobileNetV1 inference on device | ResNet18 / improved MobileNetV3 |
| Current rescue/lost notices | Explicit service connection, no fabricated notices | Official API key, photo/index/cache and filters |
| Poster | Manual dog-photo crop and editable report text | Korean/English OCR and dog-region proposals |
| Floorplan samples | Three actual CubiCasa outputs and images included | Same official model |
| New floorplan | Upload preview and manual measured geometry | Actual CubiCasa segmentation |
| Automatic furniture, walking routes, 2D/3D, save/export | Runs in browser, including new furniture | No server required |

**New-image CubiCasa and OCR require the optional service.** Large PyTorch/OCR weights are not embedded. No publicly hosted Python inference service is provided. Static HTML never pretends those models analyzed a new upload.

## Find My Dog

Select **Research gallery**, **Owner: rescued-dog notices**, or **Finder: lost-dog notices**. DogFaceNet photos are recognition examples, never current announcements.

New dog photographs default to the browser CNN and stay on device. **Run browser CNN on this photo** recomputes a selected sample, separately from precomputed ResNet results. Natural pixel dimensions and the measured pure-JavaScript CPU backend prevent CSS/GPU differences. Decoded-pixel-identical images are excluded in the browser; the server uses decoded-pixel hashes, including renamed uploads.

Review candidate pairs, shortlist locally, export JSON and record human review decisions on official notices. Similarity cutoffs can return no candidate. They are **uncalibrated user filters**, not identity decisions. A dog may be absent, missed by detection, or outside the fetched date/region subset. Cosine similarity is not identity confidence.

For posters, select opposite corners of the dog photo and apply the crop. Optional **EasyOCR/CRAFT/Korean G2** proposes text, dates and labeled places; **COCO SSDLite** proposes whole-dog regions. Review every suggestion. OCR is not a VLM. The actual smoke test misread a phone number; the error is retained in [OCR evidence](docs/POSTER_OCR.md).

### Official APMS data

Exact current official Swagger contracts and actual no-key responses are retained in [docs/api_sources](docs/api_sources). [Field mapping, authentication and license review](docs/PUBLIC_DATA.md):

- [Rescue API](https://www.data.go.kr/data/15098931/openapi.do): `abandonmentPublicService_v2/abandonmentPublic_v2`; `endde`; `popfile1` through `popfile8`.
- [Lost-animal API](https://www.data.go.kr/data/15141910/openapi.do): `lossInfoService/lossInfo`; **`ended`**; `popfile`.
- Both require `serviceKey`. Actual unauthenticated probes returned **HTTP 401 / SERVICE_KEY_IS_NULL**. **Authenticated metadata/photo retrieval remains unverified: no approved key was supplied.** Contract mocks are labeled as mocks.
- Both official pages label use free and unrestricted. This is not an invented CC0 declaration or permission to redistribute personal information.
- `happenDt` is the **receipt date**, not a precise finding/loss time. Available notice number, place, breed, status and public shelter phone are shown. Missing fields remain unavailable. No original detail URL is documented: the app links to the official portal for lookup rather than fabricating a URL.
- Reporter names/phones and RFID are excluded from API output/caches. Uploads are temporary. Cached official photos have EXIF removed. Keys stay in the server environment, never HTML or Git.
- Live indexing covers at most 40 notices, two photos each and a time budget. Partial coverage and download failures are reported. Photos are restricted to verified official hosts; unexpected hosts fail explicitly.

No lawful anonymous nationwide feed of current rescue/lost photos was established. Included **DogFaceNet** photos are a real no-key research alternative, not a live notice substitute.

## Room Planner

1. Select a real predicted plan, upload a plan, or create a rectangle from measured dimensions.
2. Calibrate two points against a known length. No physical scale is guessed. Correct room/wall/door-clearance/window/fixture rectangles as needed; add door swings as clearance regions.
3. Add furniture and edit size, copies, room, rotation and preference.
4. Generate arrangements. Seeded multi-start search ranks space, circulation and balance after enforcing hard footprint constraints: room containment, holes/exterior, walls, doors, fixtures and furniture collisions.
5. Grid BFS uses the room/door polygon union, full walking-width squares and swept edge rectangles. Previously reachable room/door/furniture access remains connected. Original disconnected model components remain disclosed.
6. Compare up to three meaningfully different feasible layouts with component scores, routes and unplaced requests. Fewer results explain the search limit; this is not proof of infeasibility. Restore unplaced requests to edit/retry.
7. Drag, rotate, resize or rerun. Invalid manual edits remain visible with warnings. Orbit/zoom the projected 3D cuboids; save/load locally or restore/export JSON and 2D SVG.

Requirements use a **verifiable English grammar**, not an LLM/VLM: `desk near window; bed in bedroom; keep 0.6 m walkway`. Preferences: `near window`, `against wall`, `centered`. Unsupported clauses are reported.

Results depend on predicted geometry and user measurements. Full swept footprints are checked against supplied polygons, while positions are searched on a grid. Real building geometry, omitted obstacles, door swings, accessibility standards and aesthetics are not certified. 3D heights are illustrative. No furnished-layout ground truth or learned-layout accuracy benchmark was available.

## Actual measurements

Commit **1724b88** and [its reports](docs/baseline_1724b88) are preserved. Fresh Windows CPU runs retain **80 identities / 226 gallery / 80 queries, seed 2026** for every method. No fine-tuning or successful-case selection.

| Encoder | Recall@1 | Recall@5 |
|---|---:|---:|
| Retained ResNet18 ImageNet V1 | 70/80 = 87.5% | 78/80 = 97.5% |
| MobileNetV3 Large ImageNet V2 | 72/80 = 90% | 80/80 = 100% |
| SSDLite dog crop + ResNet18 | 70/80 = 87.5% | 80/80 = 100% |
| Browser MobileNetV1 alpha 0.25 | 57/80 = 71.25% | 72/80 = 90% |

The browser model trades recall for small weights and independent operation. These closed-set results are not field accuracy. The detector found dogs in 273/306 aligned photos; 33 benchmark-only fallback originals are recorded. Leave-identity-out unknown proxy results do not establish real unknown-dog performance.

Fresh official CubiCasa evaluation against three original test SVGs: **room mIoU 0.643775, icon mIoU 0.604836, door IoU 0.625563**. Approximately one-millionth differences from Linux are numerical variation. Only the annotation parser has a documented NumPy 2 scalar compatibility fix; architecture/weights are unchanged.

Evidence: [model comparison](dist/data/dog_model_comparison.json), [browser evaluation](dist/data/browser_dog_evaluation.json), [floorplan confusion matrices](dist/data/floorplan_evaluation.json), [fresh model validation](docs/MODEL_VALIDATION_2026_12_01.md), [independent layout oracle](docs/LAYOUT_VALIDATION.md), [OCR evidence](docs/poster_ocr_validation.json), [delivery checks](docs/DELIVERY_VALIDATION.md). Synthetic geometry/OCR inputs are labeled and never shown as real notices.

## Optional Python model/API service

The HTML needs none of these steps. Developers can use original Python 3.12/Linux `requirements.txt`, or freshly tested Python 3.14/Windows `requirements-windows.txt`.

```bash
git clone https://github.com/wodoa44-dot/TermProj_infgi.git
cd TermProj_infgi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_all.py
python -m dog_backend.compare --download
python -m pip install -r requirements-ocr.txt
python -m dog_backend.poster --download-models
python dev_server.py
```

Windows: `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, then install `requirements-windows.txt`. Open <http://127.0.0.1:3000>. Downloads are explicit developer preparation; inference never silently downloads weights. Source/checkpoint URLs and checksums are retained by downloaders and [third-party notices](THIRD_PARTY_NOTICES.md).

Set approved APMS keys **in the server environment** using `.env.example` names:

```bash
export APMS_SERVICE_KEY='your approved decoded key'
python dev_server.py
```

PowerShell: `$env:APMS_SERVICE_KEY = 'your approved decoded key'`. The Python entry point does not automatically load `.env`. Docker Compose reads a local ignored `.env`. Separate `APMS_RESCUE_SERVICE_KEY` / `APMS_LOSS_SERVICE_KEY` override the common key. Never put keys in the browser or Git. Separately hosted HTML can connect to a service with exact origins set in `FIELDWORK_ALLOWED_ORIGINS`.

### Docker configuration

```bash
docker compose up html
docker compose --profile inference up --build inference
```

Static HTML: <http://localhost:8080>. Full service: <http://localhost:3000>. The inference image downloads dependencies and models at build time and needs network plus several GB of disk/RAM. **Docker is not installed on the validation machine; the build configuration is supplied but untested.** No external Python host or API key is provisioned.

## Reproduce checks and HTML

```bash
python -m pytest -q
node tests/test_geometry.cjs
node tests/test_optimizer.cjs
node tests/test_browser_dog.cjs
node scripts/validate_layouts.cjs
python tests/test_layout_shapely.py
python scripts/validate_poster.py
python scripts/build_standalone.py
```

The browser test runs real weights with network disabled. Independent Shapely checks polygons and continuous walking corridors. Contract fixtures are mocks; real upload tests need prepared assets or skip explicitly. Browser checks include actual CNN recomputation, arrangements, 3D and save/load.

To reproduce the browser embeddings (developer-only):

```bash
npm install --prefix .cache/browser-tools @tensorflow/tfjs@4.22.0 jpeg-js@0.4.4
python scripts/prepare_browser_assets.py
node scripts/evaluate_browser_dog.cjs
python scripts/build_standalone.py
```

## Attribution and course boundaries

DogFaceNet: Guillaume Mougeot and collaborators, [CC BY 4.0](https://zenodo.org/records/12578449). CubiCasa data: [CC BY-NC-SA 4.0](https://zenodo.org/records/2613548); source/model: CC BY-NC 4.0. Browser TensorFlow.js/Google Keras model: Apache 2.0 with original hashes. Polygon clipping: MIT, bundled locally. [Full notices](THIRD_PARTY_NOTICES.md) retain separate scopes. Included floorplan adaptations remain noncommercial/share-alike.

Keep actual incremental Git history and team members' real contributions. The team must prepare its own presentation. **No PPT was generated.**
