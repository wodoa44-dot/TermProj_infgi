# Provenance and attribution

## Dataset photographs and identity labels

The aligned dog photographs and published train/test identity lists were downloaded from the original author's record, **The DogFaceNet datasets**, DOI [10.5281/zenodo.12578449](https://doi.org/10.5281/zenodo.12578449).

The [Zenodo record API](https://zenodo.org/api/records/12578449) was actually retrieved. Its dataset metadata explicitly declares `license.id = "cc-by-4.0"` and `access_right = "open"`. This is a dataset-specific declaration, not an inference from a software repository license. The declaration and downloaded file hashes are recorded in `PROVENANCE.json`.

**Attribution:** Guillaume Mougeot, *The DogFaceNet datasets* (2024), DOI 10.5281/zenodo.12578449, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Related publication: Guillaume Mougeot, Dewei Li, and Shuai Jia, *A Deep Learning Approach for Dog Face Verification and Recognition*, PRICAI 2019. [Original code and citation](https://github.com/GuillaumeMougeot/DogFaceNet).

The demo copies selected original aligned 224-by-224 JPEG files byte for byte. No faces are generated or replaced. The identity labels are original dataset identifiers; no dog names, owner identities, shelter addresses, or missing dates are supplied or inferred. Retain this attribution with any distributed examples. The application software license does not replace the photographs' dataset license.

## Pretrained image encoder

- Architecture: torchvision ResNet18.
- Pretrained weights: `IMAGENET1K_V1`; ImageNet-1K pretraining, with no dog-identity fine-tuning.
- Official file: <https://download.pytorch.org/models/resnet18-f37072fd.pth>.
- Verified SHA-256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
- Software: torchvision 0.20.1; the installed package's BSD 3-Clause license is copied into `THIRD_PARTY_NOTICES.txt`.
- Weights are excluded from Git and retrieved by the explicit download script. A separate weight-license grant is not inferred from the software license.

## Measured experiment

The generated evaluation uses 80 selected identities from the published test-identity list, 80 distinct query photographs, and 226 gallery photographs. The model actually ran on the CPU. Recall@1 was 70/80 (87.5%); Recall@5 was 78/80 (97.5%). These numbers describe the specified small, closed-set retrieval experiment, not real shelter performance. All exact decoded-pixel query/gallery duplicates were excluded. The first 12 selected queries are shown without selecting for successful retrieval, each with 20 genuine ranked identity candidates. The evaluation continues to use only the first one or five candidates respectively.

The machine-readable evaluation includes the seed, selected identities, gallery size, exact hit counts, and preprocessing protocol. `python -m dog_backend.download` and `python -m dog_backend.prepare` reproduce the dataset subset and measured outputs.
