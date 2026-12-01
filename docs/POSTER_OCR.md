# Optional local poster OCR

The poster workflow uses actual public pretrained **EasyOCR 1.7.2**, with **CRAFT** text detection and the **Korean G2** recognition checkpoint for Korean plus English. It can additionally use the repository's **torchvision SSDLite320 MobileNetV3 COCO dog detector** to suggest dog crop rectangles. This is OCR plus object detection and an explicit structured parser; **no VLM/LLM or OpenAI API is used**.

## Setup and sources

Install inside the project environment, then explicitly prepare the model cache once:

```bash
python -m pip install -r requirements-ocr.txt
python -m dog_backend.poster --download-models
python -m dog_backend.poster --image path/to/poster.png
```

Optional dog-region detection uses the separately documented checkpoint:

```bash
python -m dog_backend.compare --download
```

Inference has `download_enabled=False`; neither import nor analyzing an upload fetches weights. Missing optional dependencies/weights produce setup instructions. This Python OCR route requires a prepared local/deployed inference server; the installation-free static HTML does not contain or silently download these approximately 99 MB of OCR weights.

Primary sources:

- [Pinned EasyOCR source](https://github.com/JaidedAI/EasyOCR/tree/v1.7.2), [reader implementation](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/easyocr/easyocr.py), and [official model hub](https://www.jaided.ai/easyocr/modelhub/).
- [CRAFT official release archive](https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip): extracted `craft_mlt_25k.pth`, 83,152,330 bytes; official config MD5 `2f8227d2def4037cdb3b34389dcf9ec1`; measured SHA-256 `4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17`.
- [Korean G2 official release archive](https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/korean_g2.zip): extracted `korean_g2.pth`, 16,081,533 bytes; official config MD5 `befecf7b1ca2fffb5af814a51443682d`; measured SHA-256 `ecdead53c909748aad74bc2f2beeab3e3ad751134db6335e97ea19f879ca407e`.
- [Pinned upstream Apache-2.0 license](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/LICENSE). Preserve upstream notices when redistributing. Weights remain in the ignored local cache, not Git.

## Actual validation and limits

[Recorded actual OCR evidence](poster_ocr_validation.json) and [generated input](../tests/fixtures/poster_ocr_synthetic.png) are from **2026-12-01**. The input is prominently labeled **SYNTHETIC OCR TEST — NOT AN ANIMAL NOTICE**. It contains generated English/Korean text only, no actual missing dog, reporter, or official announcement.

The actual pretrained model read the explicit date and both English/Korean location lines correctly. It initially read the synthetic contact `010-0000-0000` as `070-0000-OOOO`; this is an observed OCR error. Contact suggestions therefore require manual correction. The updated parser recognizes a labeled contact candidate and redacts its entire line even when the numeric transcription is uncertain; it does not claim that the guessed number is correct. Exact phone transcription is separately recorded as false. This single high-contrast input is a smoke test, **not an accuracy benchmark on real posters**. Dog detection is validated separately with real dog images; no dog-detection success is claimed for this text-only input.

Reproduce the actual OCR check with an installed Korean-capable TrueType font:

```powershell
.venv/Scripts/python.exe scripts/validate_poster.py --font C:/Windows/Fonts/malgun.ttf
```

On another system, pass an installed Korean/Latin font path with `--font`. The validation script does not download a font or checkpoint.

Parser/mocked workflow contracts run without downloading models:

```bash
python -m unittest tests.test_poster -v
```

They test explicit valid/invalid/ambiguous dates, English/Korean labeled locations, contact privacy, observed OCR character confusion, explicit private review, crop-proposal plumbing and mandatory review/no-VLM labels. Mock results are synthetic and never inserted into the announcement gallery.

## Integration API and privacy

`analyze_poster(image, include_private=False, detect_dogs=True)` accepts a PIL image or a file path, returns original-coordinate OCR polygons and proposed dog rectangles, and persists **no image, crop, OCR text, or report**. Every result sets `review_required=true`, `confirmed=false`.

`fields` includes `date_candidates`, `place_candidates`, `contact_found` and `contact_count`. These are suggestions from explicit patterns, not verified report metadata. Exact event meaning, unlabeled place names and ambiguous dates are never inferred. `lines` and `text` redact recognized contact strings and labeled contact lines. `dog_regions` are whole-dog COCO proposals, **not dog-face detection**. Missed detections require a manual crop; a full poster must not silently become an identity-search crop.

For an explicit private review, `include_private=True` also returns `private_raw_text` and `fields.private_contacts` with raw/transcription-normalized candidates. Keep these only in the current private review, never in public exports, logs, browser shared storage or the official-record index. Normalized contact suggestions retain an uncertainty flag. The source pixels can still show a phone, name, address or human face even when OCR text has been redacted, so share only a user-reviewed dog crop. Confirming these suggestions does not publish an official missing-animal report or establish a dog's identity.
