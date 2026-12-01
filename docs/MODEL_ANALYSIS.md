# Model analysis

## What actually runs

This project contains two applications backed by **pretrained CNN vision baselines**. Neither pipeline is a vision-language model: there is no text encoder, language decoder, prompting interface, or generated explanation. Both use executable model source and real pretrained weights. **No new model training or fine-tuning is performed.** Gallery indexing, semantic postprocessing, and furniture placement are application code built around inference.

| Application | Executed model | Input to model | Model output used by app |
|---|---|---|---|
| Find My Dog | torchvision ResNet18, `IMAGENET1K_V1`, with its classifier replaced by an identity layer | RGB photo tensor `[B, 3, 224, 224]` | L2-normalized 512-dimensional image vectors for candidate retrieval |
| Room Planner | Original CubiCasa5K `hg_furukawa_original`, complete 44-channel checkpoint | Normalized floorplan tensor `[1, 3, H, W]` | 12 room and 11 icon channels, decoded into semantic masks and simplified regions |

The two models and the reported datasets were actually downloaded and run on CPU. The static website displays results produced by these runs. A new uploaded image requires the Python inference service; static hosting alone does not execute PyTorch. The shared HTTP adapter is [server.py](../server.py), and the frontend is [dist/app.js](../dist/app.js).

## 1. Find My Dog

### Model selection and loaded weights

The encoder uses the official [torchvision 0.20 ResNet18 implementation and weight specification](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.resnet18.html). These weights were pretrained for ImageNet-1K classification. The project uses the pretrained visual representation as a reproducible retrieval baseline; it does not use a DogFaceNet-trained checkpoint.

[dog_backend/encoder.py](../dog_backend/encoder.py) constructs `resnet18(weights=None)`, loads the locally downloaded state dictionary, and then replaces `model.fc` with `torch.nn.Identity()`. The convolutional layers, residual connections, and global average pooling retain their pretrained values. Removing the 1,000-class classification layer exposes the 512 features that would normally feed that layer. `model.eval()` uses inference behavior for batch normalization, and `torch.inference_mode()` disables gradient recording.

The official checkpoint is [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth), with verified SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Download and checksum code is in [dog_backend/download.py](../dog_backend/download.py). The full acquisition record is [dog_backend/PROVENANCE.json](../dog_backend/PROVENANCE.json).

### Preprocessing and tensor flow

The encoder applies EXIF orientation and converts each image to RGB. It uses `ResNet18_Weights.IMAGENET1K_V1.transforms()` directly: bilinear resize of the shorter side to 256 pixels, a central 224-by-224 crop, conversion to floating-point values in `[0, 1]`, and per-channel normalization. The RGB means are `[0.485, 0.456, 0.406]`; standard deviations are `[0.229, 0.224, 0.225]`. These settings match the official weight specification linked above.

| Stage | Shape / value |
|---|---|
| One transformed image | `[3, 224, 224]`, normalized float tensor |
| Stacked batch | `[B, 3, 224, 224]`; default encoding batch size is 24 |
| ResNet18 after removing `fc` | `[B, 512]` |
| L2 normalization over feature dimension | `[B, 512]`, one normalized vector per photo |
| Stored gallery matrix in the measured experiment | `[226, 512]`, NumPy `float32` |

For an unnormalized feature vector `f`, the exported embedding is `z = f / ||f||₂`. The implementation uses PyTorch's numerical normalization routine. A query and every gallery image pass through this same encoder and transform.

### Retrieval and identity aggregation

[dog_backend/retrieval.py](../dog_backend/retrieval.py) computes `scores = gallery_embeddings @ query_embedding`. Because the embeddings are normalized, each dot product is cosine similarity. Higher scores indicate a closer direction in the representation space. A score is **not** a probability that two photos depict the same dog.

The ranker sorts all gallery photographs by descending similarity and keeps only the first occurrence of each identity. This is equivalent to assigning each identity its **maximum eligible photo score**:

`score(identity) = max cosine(query, gallery_photo)` over that identity's gallery photos.

The returned photo is the representative that attained that score. The method does not average an identity's embeddings or scores. A stable sort preserves a deterministic ordering for tied scores. An identity with more gallery examples has more opportunities to obtain a high maximum; the experiment limits photos per identity but some identities have fewer available examples.

The query's decoded RGB pixel hash is excluded from eligible gallery entries. During preparation, exact decoded-pixel duplicates are also filtered across the chosen records. This avoids literal self matches; it does not establish that all near-duplicate photographs or related capture sessions have been removed. The public `infer(image_path, top_k=5)` callable caches the encoder and the gallery index within the process and returns each identity at most once.

### Real data and measured experiment

The source is Guillaume Mougeot's [DogFaceNet dataset record](https://zenodo.org/records/12578449), specifically `DogFaceNet_224resized.zip` and the published `classes_test.txt`. The aligned archive supplies dog identity folders containing 224-by-224 RGB photographs. The application does not infer owner names, locations, dates, or shelter contacts from these labels.

[dog_backend/prepare.py](../dog_backend/prepare.py) selects from the author's test-identity list with seed **2026**. For each selected identity it deterministically chooses one distinct query photo and up to three other gallery photos. Every query has at least one same-identity gallery photo; all other selected identities provide negative candidates. The first 12 selected queries are displayed, without filtering for successful retrieval, with up to 20 distinct identity results per example.

| Evaluation quantity | Actual value |
|---|---:|
| Selected test identities | 80 |
| Query photos | 80 |
| Gallery photos | 226 |
| Gallery identities | 80 |
| Recall@1 | 70 / 80 = **0.875** |
| Recall@5 | 78 / 80 = **0.975** |

These values come from [dist/data/dog_evaluation.json](../dist/data/dog_evaluation.json). Recall@k is the fraction of queries whose true identity appears among the first `k` distinct ranked identities. Since one query is used per identity, a single failure changes the measured recall by 1.25 percentage points.

The JSON's `inference_and_preparation_seconds` measures data selection/extraction, model initialization, and encoding of the selected gallery and queries. It is **not per-query API latency**; ranking and final artifact export occur after that timer stops. Use the current generated JSON for timing rather than treating one machine's run as a latency guarantee.

### Meaning and limits of the evaluation

This is a small **closed-set retrieval experiment**: every query is known to have a corresponding gallery identity. It does not measure rejection of dogs absent from the gallery, probability calibration, verification at a chosen threshold, or performance on a shelter's acquisition conditions. The use of the published test identities refers to the DogFaceNet split; it does not prove that all images or identities were absent from the unrelated ImageNet pretraining data.

The encoder is a general ImageNet feature extractor with no dog-identity training. Coat appearance, pose, cropping, and background can all affect its representation. The supplied images are already aligned; the live pipeline does not add a trained dog-face detector or aligner for arbitrary uploaded photographs. Correctly ranking a supplied aligned sample therefore does not establish reliable identification from an uncropped real-world scene. The application presents candidates for comparison, not an ownership or identity decision.

## 2. Room Planner

### Original architecture and complete checkpoint

The model and annotation parser come from [CubiCasa/CubiCasa5k](https://github.com/CubiCasa/CubiCasa5k), pinned to commit `c34440266665a11f4484eb06cd2e4b7d72ad76c1`. The original research is [CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis](https://arxiv.org/abs/1904.01920).

The unmodified architecture is [hg_furukawa_original.py](../floorplan_backend/vendor/CubiCasa5k/floortrans/models/hg_furukawa_original.py). It uses an initial strided convolution, residual blocks, progressively downsampled feature maps, transposed-convolution upsampling, and additive connections from shallower features. The final convolution and upsampling layer produce 44 channels. The architecture applies sigmoid only to the first 21 junction heatmaps; room and icon channels remain logits until decoded by the wrapper.

[floorplan_backend/inference.py](../floorplan_backend/inference.py) constructs the architecture with 44 output channels and loads the authors' complete `model_state` with `strict=True`. This matches the upstream evaluation architecture after its final layers are set to 44 channels. The wrapper does not run the training-only human-pose initialization because every final parameter is supplied by the full pretrained checkpoint.

The downloaded `model_best_val_loss_var.pkl` is 208,651,193 bytes, with SHA-256 `dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`. The official link, source hashes, and sample provenance appear in [floorplan_backend/provenance.json](../floorplan_backend/provenance.json). [download_assets.py](../floorplan_backend/download_assets.py) reproduces acquisition and verifies the checkpoint checksum.

### Image normalization, channels, and mask decoding

The image is converted to oriented RGB. The wrapper bounds the longest input side to 768 pixels by default and normalizes the tensor with `2 × RGB / 255 − 1`, producing values in `[-1, 1]`. It runs the cached model in evaluation mode with gradients disabled.

| Tensor / channel range | Meaning |
|---|---|
| Input `[1, 3, H, W]` | Resized RGB floorplan |
| Raw output `[1, 44, Hout, Wout]` | Multitask image predictions; spatial dimensions can reflect network rounding |
| Channels `0:21` | 21 junction heatmaps; not used by this application's contour exporter |
| Channels `21:33` | 12 room/structure logits |
| Channels `33:44` | 11 icon logits |
| Decoded room and icon arrays | Two class-index masks at the original image height and width |

The semantic logits are bilinearly resized to the original image dimensions before applying softmax and selecting each pixel's highest-scoring class. Thus the exported masks and vertices refer to the original image, even when inference used a smaller tensor.

Room classes include Background, Outdoor, Wall, Kitchen, Living room, Bedroom, Bathroom, Hallway, Railing, Storage, Garage, and Other room. Icon classes include Empty, Window, Door, Closet, Electrical appliance, Toilet, Sink, Sauna bench, Fireplace, Bathtub, and Chimney. The upstream SVG parser maps the dataset's finer annotation categories into these evaluation classes.

### Semantic masks versus exported contours

The application traces connected semantic components with OpenCV, simplifies their exterior contours, retains interior `holes`, and removes very small regions. Walls and railings form the wall-obstacle group. Doors, windows, and fixtures come from the icon mask. A `meanModelProbability` value is the mean semantic softmax value within the region, not a calibrated probability that the contour is correct.

This export is a simplified semantic-contour pipeline. It does not reproduce the original paper's full junction-based polygon reconstruction or apply a rotation ensemble. A single architectural room may be split into several predicted components, and narrow structures may be missing or irregular. `areaPixels` reports the exterior OpenCV contour area and does not subtract interior holes.

Interior rings matter: a connected wall boundary can surround an entire open room. A point belongs to the solid region only when it is inside the exterior and outside its holes. Rendering and collision checks must preserve this distinction; the frontend uses region rings rather than treating every exterior as a solid filled object.

### Evaluation against actual SVG annotations

[floorplan_backend/build_demo.py](../floorplan_backend/build_demo.py) evaluates the first three entries of the official 400-image test split from [Zenodo record 2613548](https://zenodo.org/records/2613548). Each sample consists of the original `F1_scaled.png` and its `model.svg`. The authors' [House parser](../floorplan_backend/vendor/CubiCasa5k/floortrans/loaders/house.py) rasterizes the SVG at that image's original dimensions. Ground truth enters only this evaluation path; the inference callable receives the image alone.

The evaluation compares the **raw semantic class masks before contour filtering or simplification**, using a 12-by-12 room confusion matrix and an 11-by-11 icon confusion matrix. For each class, `IoU = intersection / union`. Mean IoU averages classes whose predicted or true union is nonempty. A false-positive-only class receives zero; a class absent from both maps is excluded and reported as null. The report also includes pixel accuracy and mean IoU excluding background.

| Test folder | Room mIoU | Icon mIoU |
|---|---:|---:|
| `high_quality_architectural/1191` | 0.667886 | 0.681715 |
| `high_quality_architectural/2536` | 0.686881 | 0.626542 |
| `high_quality_architectural/2530` | 0.682655 | 0.523292 |
| Aggregated pixel confusion matrices | **0.643776** | **0.604834** |

The aggregate door-class IoU is **0.625563**. Aggregate room and icon pixel accuracies are 0.880643 and 0.969955 respectively. The empty icon background contributes many pixels, so its high pixel accuracy should be interpreted alongside per-class IoU. The source report is [dist/data/floorplan_evaluation.json](../dist/data/floorplan_evaluation.json).

Aggregate mIoU is computed after summing confusion matrices, not by averaging the three per-image means. These fixed samples were not chosen by performance. The result is a three-image demonstration at bounded input resolution, not a reproduction of the paper's full benchmark. The metric does not establish polygon topology quality, door-instance recall, physical measurement accuracy, or furniture-placement success.

### Scale calibration and furniture logic

No trained component estimates meters per pixel or predicts a preferred furniture layout. The user marks two image points and supplies their known physical separation. The frontend computes `pixelsPerMeter = pixelDistance / knownMeters`. Furniture width and depth in meters are converted with this factor and represented as movable, rotatable rectangles in image coordinates.

The placement checks in [dist/app.js](../dist/app.js) use deterministic point, edge, and region geometry to flag wall/door overlaps, furniture overlaps, image-boundary crossings, and corners outside predicted room regions. These checks inherit segmentation, contour simplification, and scale errors. In particular, checking room membership at the furniture corners does not prove that the complete footprint lies inside an arbitrarily concave room. A displayed door region is not a full model of its swing or required clearance.

The model supplies estimated geometry; user calibration supplies scale; the editor supplies furniture interaction and overlap checks. None of these outputs is an assessment of structural safety, accessibility, or building compliance.

## 3. Evidence and reproducibility

The [root README](../README.md) contains environment setup and local-server instructions. Backend reproduction commands are:

```bash
python -m dog_backend.download
python -m dog_backend.prepare --identities 80 --photos-per-identity 4 --seed 2026
python -m floorplan_backend.download_assets --samples 3
python -m floorplan_backend.build_demo --max-side 768
```

Large pretrained weights and local retrieval indexes are not source-code assets; the download/preparation scripts rebuild them. The generated JSON files distinguish precomputed sample results from live inference, and provenance records identify the data and weights actually used. [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) distinguishes dataset licenses, vendored source licenses, and pretrained-weight provenance.
