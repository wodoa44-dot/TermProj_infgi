# Dog candidate retrieval backend

This prototype ranks labelled dog photographs using the 512-dimensional penultimate features of **torchvision ResNet18, IMAGENET1K_V1**. It runs on CPU. The classifier head is removed and feature vectors are L2-normalized. The ranking score is cosine similarity.

This is an ImageNet visual baseline, **not a model trained to identify individual dogs**, not a generative VLM, and not a calibrated identity-verification service. Only dog images are used in the supplied gallery.

## Prepare

Use the repository's shared Python environment from the repository root:

```bash
.venv/bin/python -m dog_backend.download
.venv/bin/python -m dog_backend.prepare --identities 80 --photos-per-identity 4
```

The downloader reads the original author's Zenodo record, follows its file URLs, checks the supplied MD5 checksums, and records local SHA-256 hashes. It also downloads the official torchvision weights and verifies the published hash prefix. Network operations are explicit; importing the module never downloads anything.

Required packages: PyTorch 2.5.1, torchvision 0.20.1, NumPy, and Pillow. CPU wheels are sufficient.

## Runtime API

```python
from dog_backend.retrieval import infer

matches = infer("/path/to/dog_photo.jpg", top_k=5)
```

The response is a list with `id`, `image`, `similarity`, `identity`, and `label` fields. Each identity appears at most once. Exact decoded-pixel self matches are excluded. A missing model/index raises an explicit error rather than returning fabricated results. A singleton encoder is cached for subsequent calls.

The exported images use paths relative to the site root, for example `data/dog_images/dog-123-abcdef.jpg`. Copy the **contents** of `artifacts/` into the site's `data/` directory. `dogs.json` contains real, precomputed top-20 unique-identity rankings for each displayed sample, so the browser can display 6, 9, 12, or 20 candidates without inventing results. `stored_top_k` records this setting; `--demo-top-k` can change it from 5 to 50. Arbitrary uploaded queries require the Python backend. Static browser hosting does not run this model.

## Evaluation protocol

The aligned DogFaceNet ZIP and the author's `classes_test.txt` define eligible identities. A seeded selection chooses up to 80 identities. For each identity, one distinct photo is the query and up to three other photos enter the gallery. Decoded-pixel duplicates are removed. Search ranks all gallery photographs and collapses repeated identities by their highest score.

`dog_evaluation.json` is generated only after actual model inference. It reports Recall@1 and Recall@5, exact hit counts, query/gallery sizes, the seed, selected identities, and duplicate-removal counts. Recall@5 uses only the first five candidates even when the exported ranking is longer. The first 12 selected query examples are displayed without filtering by success. This is a small closed-set retrieval test, not an estimate of real shelter performance. Each query has a matching identity in the gallery; unknown-dog rejection is not evaluated.

An ImageNet baseline can respond to background, pose, or coat appearance rather than stable individual identity. A dog-specific metric-learning model, representative real shelter photographs, unknown-identity cases, and probability calibration would be needed before operational use.

## Data and model provenance

- Original aligned dataset and identity split files: <https://zenodo.org/records/12578449>
- Dataset code/paper: <https://github.com/GuillaumeMougeot/DogFaceNet>
- Publication: Guillaume Mougeot, Dewei Li, and Shuai Jia. *A Deep Learning Approach for Dog Face Verification and Recognition*. PRICAI 2019.
- ResNet18 architecture and documented preprocessing: <https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.resnet18.html>
- Weights: <https://download.pytorch.org/models/resnet18-f37072fd.pth>

The original author's Zenodo API record explicitly declares the dataset as **CC BY 4.0**. See `PROVENANCE.md` and `PROVENANCE.json` for the verified dataset declaration, attribution, and checksums. The software license does not replace the photographs' dataset license. The dataset contains no owner contacts, shelter locations, missing dates, or adoption outcomes. No such facts are invented by this module.

Large archives, model weights, and the local index remain in `.cache/` and are excluded from Git. Generated artefacts contain real dataset examples for the educational prototype; they are distinct from application source code.
