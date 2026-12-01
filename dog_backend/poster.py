"""Optional local poster OCR and dog-region proposals; no VLM is claimed.

Inference does not download models, persist uploads, log OCR text, publish a
report or confirm an identity. Every extracted field requires human review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

from .encoder import open_rgb

ROOT = Path(__file__).resolve().parent
OCR_WEIGHTS = ROOT / ".cache" / "ocr"
OCR_SOURCE = "https://github.com/JaidedAI/EasyOCR/tree/v1.7.2"
OCR_MODEL_HUB = "https://www.jaided.ai/easyocr/modelhub/"
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+82[\s.-]?(?:10|[2-6][1-5]?|70)|0(?:1[016789]|2|[3-6][1-5]|70))[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
DATE_PATTERN = re.compile(r"(?<!\d)(20\d{2})\s*(?:[-/.]|년)\s*(\d{1,2})\s*(?:[-/.]|월)\s*(\d{1,2})\s*일?(?!\d)")
PLACE_PATTERN = re.compile(r"(?:location|last\s*seen(?:\s*at)?|found\s*at|missing\s*at|분실\s*장소|실종\s*장소|발견\s*장소|장소)\s*[:：-]\s*(.+)", re.I)
CONTACT_LINE_PATTERN = re.compile(r"\b(contact|phone|telephone|tel)\b[ \t]*[:：-][ \t]*(.+)|(?:연락처|전화번호|전화)[ \t]*[:：-][ \t]*(.+)", re.I)


def redact_contacts(text: str) -> str:
    redacted = EMAIL_PATTERN.sub("[private email]", PHONE_PATTERN.sub("[private phone]", str(text)))
    # OCR often changes 0 to O. Redact labeled contact lines even when the
    # transcription is too uncertain to match the strict numeric pattern.
    return CONTACT_LINE_PATTERN.sub("Contact: [private contact]", redacted)


def parse_report_fields(text: str, *, include_private: bool = False) -> dict:
    """A deterministic, bounded suggestion parser; not an LLM or notice source."""
    text = str(text)[:30000]
    dates = []
    for match in DATE_PATTERN.finditer(text):
        try:
            candidate = date(*(int(x) for x in match.groups())).isoformat()
        except ValueError:
            continue
        if candidate not in dates:
            dates.append(candidate)
    places = []
    for line in text.splitlines():
        match = PLACE_PATTERN.search(line)
        if match:
            value = redact_contacts(match.group(1).strip())[:300]
            if value and value not in places:
                places.append(value)
    phones = list(dict.fromkeys(match.group(0).strip() for match in PHONE_PATTERN.finditer(text)))
    emails = list(dict.fromkeys(EMAIL_PATTERN.findall(text)))
    contact_lines = []
    normalized_contacts = []
    for line in text.splitlines():
        match = CONTACT_LINE_PATTERN.search(line)
        if match:
            raw = match.group(2) or match.group(3) or ""
            contact_lines.append(raw[:300])
            # Only labeled contact strings get a suggestion for common OCR
            # confusions. The raw reading stays available in private review.
            normalized = raw.translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"}))
            normalized_contacts.extend(m.group(0) for m in PHONE_PATTERN.finditer(normalized))
    result = {"date_candidates": dates[:20], "place_candidates": places[:20],
              "contact_found": bool(phones or emails or contact_lines),
              "contact_count": max(len(phones) + len(emails), len(contact_lines)),
              "parser": "Explicit date/contact patterns and labeled English/Korean location lines",
              "review_required": True, "confirmed": False,
              "limitations": "Dates have no inferred event meaning. Unlabeled places, ambiguous dates and OCR errors require manual editing."}
    if include_private:
        result["private_contacts"] = {"phones": phones[:20], "emails": emails[:20],
                                      "raw_labeled_candidates": contact_lines[:20],
                                      "normalized_phone_suggestions": list(dict.fromkeys(normalized_contacts))[:20],
                                      "normalized_suggestions_require_correction": True,
                                      "usage": "Private local review only; excluded from shared output."}
    return result


def _weight_metadata() -> dict:
    try:
        from easyocr.config import detection_models, recognition_models
    except ImportError as exc:
        raise FileNotFoundError("Optional OCR library missing. Install requirements-ocr.txt in the project environment.") from exc
    return {"craft": detection_models["craft"], "korean_g2": recognition_models["gen2"]["korean_g2"]}


def ocr_status() -> dict:
    try:
        metadata = _weight_metadata()
    except FileNotFoundError:
        return {"status": "not_installed", "model": "EasyOCR 1.7.2 / CRAFT + Korean G2", "vlm": False}
    missing = [model["filename"] for model in metadata.values() if not (OCR_WEIGHTS / model["filename"]).is_file()]
    return {"status": "not_prepared" if missing else "weights_present", "missing_weights": missing,
            "model": "EasyOCR 1.7.2 / CRAFT + Korean G2", "languages": ["ko", "en"], "vlm": False,
            "setup_command": "python -m dog_backend.poster --download-models",
            "note": "Weight presence alone is not an inference validation result."}


@lru_cache(maxsize=1)
def _reader():
    import torch
    torch.set_num_threads(4)
    metadata = _weight_metadata()
    if any(not (OCR_WEIGHTS / model["filename"]).is_file() for model in metadata.values()):
        raise FileNotFoundError("Optional OCR weights missing. Run python -m dog_backend.poster --download-models first.")
    import easyocr
    if easyocr.__version__ != "1.7.2":
        raise RuntimeError("Poster OCR is pinned to easyocr==1.7.2. Install requirements-ocr.txt.")
    return easyocr.Reader(["ko", "en"], gpu=False, model_storage_directory=str(OCR_WEIGHTS),
                          user_network_directory=str(OCR_WEIGHTS / "user_network"),
                          download_enabled=False, verbose=False, quantize=True)


def analyze_poster(image, *, include_private: bool = False, detect_dogs: bool = True,
                   detector=None, ocr_reader=None) -> dict:
    """Return redacted OCR text, editable suggestions and proposed crop boxes.

    include_private=True additionally returns raw text/contact suggestions to
    the caller for private review. Never save that response in a public gallery.
    Crops are coordinate proposals, not face detection or identity confirmation.
    """
    import numpy as np
    rgb = open_rgb(image)
    if rgb.width * rgb.height > 30_000_000:
        raise ValueError("Poster exceeds the 30-megapixel limit.")
    started = time.perf_counter()
    reader = ocr_reader if ocr_reader is not None else _reader()
    rows = reader.readtext(np.asarray(rgb), detail=1, paragraph=False, workers=0,
                           batch_size=1, canvas_size=1920, mag_ratio=1.0)
    lines = []
    private_lines = []
    for row in rows[:300]:
        box, text, confidence = row
        text = str(text)[:1000]
        geometry = [[round(float(x), 2), round(float(y), 2)] for x, y in box]
        lines.append({"box": geometry, "text": redact_contacts(text),
                      "confidence": round(float(confidence), 6), "review_required": True})
        private_lines.append(text)
    raw_text = "\n".join(private_lines)
    regions = []
    detection = {"status": "disabled", "model": "torchvision SSDLite320 MobileNetV3 / COCO", "face_detector": False}
    if detect_dogs:
        try:
            if detector is None:
                from .enhancement import DogDetector
                detector = DogDetector()
            regions = detector.detect(rgb)
            detection["status"] = "live"
            detection["note"] = "COCO dog boxes may miss small photos, faces or stylized images. Select/correct the crop manually."
        except FileNotFoundError:
            detection["status"] = "not_prepared"
            detection["note"] = "Optional detector weights missing. Use a manually reviewed crop or run python -m dog_backend.compare --download."
    result = {"model": {"name": "EasyOCR 1.7.2 / CRAFT + Korean G2", "status": "live",
                         "source": OCR_SOURCE, "weights": OCR_MODEL_HUB,
                         "languages": ["ko", "en"], "vlm": False},
              "image_size": {"width": rgb.width, "height": rgb.height},
              "lines": lines, "text": redact_contacts(raw_text),
              "fields": parse_report_fields(raw_text, include_private=include_private),
              "dog_regions": regions, "dog_detection": detection,
              "review_required": True, "confirmed": False,
              "privacy": "Uploads and crops are not persisted by this function. Contact strings are redacted from shared text; source pixels can still contain private information.",
              "elapsed_seconds": round(time.perf_counter() - started, 3),
              "limitations": ["OCR plus a COCO object detector, not a vision-language model.",
                              "All text, dates, locations and crop boxes require user correction/confirmation.",
                              "No official report is created, searched or verified by poster extraction alone.",
                              "A full poster can include faces, addresses and contact text. Share only a reviewed dog crop."]}
    if include_private:
        result["private_raw_text"] = raw_text
    return result


def download_models() -> dict:
    """Explicit setup only: official release archives, bounded and checksummed."""
    import easyocr
    if easyocr.__version__ != "1.7.2":
        raise RuntimeError("This setup is pinned to easyocr==1.7.2; use requirements-ocr.txt.")
    metadata = _weight_metadata()
    OCR_WEIGHTS.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, model in metadata.items():
        target = OCR_WEIGHTS / model["filename"]
        if not target.is_file() or hashlib.md5(target.read_bytes()).hexdigest() != model["md5sum"]:
            temporary = OCR_WEIGHTS / (name + ".zip.part")
            transferred = 0
            with urllib.request.urlopen(model["url"], timeout=60) as response, temporary.open("wb") as output:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    transferred += len(chunk)
                    if transferred > 160 * 1024 * 1024:
                        raise RuntimeError("Official OCR archive exceeds the setup size bound.")
                    output.write(chunk)
            with zipfile.ZipFile(temporary) as archive:
                info = archive.getinfo(model["filename"])
                if info.file_size > 160 * 1024 * 1024:
                    raise RuntimeError("OCR model exceeds the extraction size bound.")
                weights = archive.read(info)
            if hashlib.md5(weights).hexdigest() != model["md5sum"]:
                raise RuntimeError("OCR weight does not match the checksum in the pinned official config.")
            replacement = target.with_suffix(".tmp")
            replacement.write_bytes(weights)
            replacement.replace(target)
            temporary.unlink()
        entries.append({"name": name, "filename": model["filename"], "url": model["url"],
                        "bytes": target.stat().st_size, "official_md5": model["md5sum"],
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    manifest = {"library": "EasyOCR", "version": easyocr.__version__, "source": OCR_SOURCE,
                "model_hub": OCR_MODEL_HUB, "languages": ["ko", "en"], "files": entries,
                "prepared_at": datetime.now(timezone.utc).isoformat(),
                "license": "Apache-2.0 (EasyOCR upstream repository); retain upstream notices when redistributing."}
    (OCR_WEIGHTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-models", action="store_true", help="Explicitly fetch the pinned official OCR weights.")
    parser.add_argument("--image", type=Path, help="Analyze an image; output is redacted and requires review.")
    args = parser.parse_args()
    if args.download_models:
        print(json.dumps(download_models(), indent=2))
    elif args.image:
        print(json.dumps(analyze_poster(args.image), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(ocr_status(), indent=2))


if __name__ == "__main__":
    main()
