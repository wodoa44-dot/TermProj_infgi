"""Run actual OCR on a clearly synthetic text fixture, never a real notice.

Requires explicitly prepared EasyOCR weights; no download occurs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont
from dog_backend.poster import analyze_poster, OCR_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True, help="An installed TrueType font supporting Korean and Latin text.")
    args = parser.parse_args()
    if not args.font.is_file():
        raise FileNotFoundError("Choose an installed font; no font is downloaded automatically.")
    folder = ROOT / "tests" / "fixtures"
    folder.mkdir(exist_ok=True)
    fixture_path = folder / "poster_ocr_synthetic.png"
    image = Image.new("RGB", (1200, 650), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(str(args.font), 38)
    font = ImageFont.truetype(str(args.font), 46)
    draw.text((40, 25), "SYNTHETIC OCR TEST - NOT AN ANIMAL NOTICE", fill="black", font=title)
    for y, text in [(115, "Date: 2026-11-30"), (210, "Location: Seoul park"),
                    (305, "Contact: 010-0000-0000"), (400, "분실 장소: 서울 공원")]:
        draw.text((40, y), text, fill="black", font=font)
    draw.text((40, 525), "Generated text only. No animal/reporter is depicted.", fill="black", font=title)
    image.save(fixture_path)
    output = analyze_poster(image, detect_dogs=False, include_private=True)
    phone_transcription_exact = "010-0000-0000" in output.pop("private_raw_text")
    output["fields"].pop("private_contacts", None)
    fields = output["fields"]
    checks = {"date_exact": "2026-11-30" in fields["date_candidates"],
              "english_place_exact": "Seoul park" in fields["place_candidates"],
              "korean_place_exact": "서울 공원" in fields["place_candidates"],
              "contact_detected": fields["contact_found"],
              "contact_redacted": "010-0000-0000" not in json.dumps(output)}
    evidence = {"checked_date": "2026-12-01", "actual_model_execution": True,
                "input_kind": "Synthetic English/Korean text-only OCR fixture; not an animal announcement",
                "fixture": "tests/fixtures/poster_ocr_synthetic.png",
                "fixture_sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                "font_name": args.font.name, "python": platform.python_version(),
                "checks": checks, "checks_passed": sum(checks.values()), "checks_total": len(checks),
                "phone_transcription_exact": phone_transcription_exact,
                "phone_transcription_note": "The first actual run read 010-0000-0000 as 070-0000-OOOO. Labeled contact suggestions are redacted and require correction; no reliable phone OCR accuracy is claimed.",
                "ocr_output": output,
                "model_manifest": json.loads((OCR_WEIGHTS / "manifest.json").read_text(encoding="utf-8")),
                "limits": ["One generated high-contrast fixture only; not an accuracy benchmark for real missing-dog posters.",
                           "Dog detection/crop is validated separately with actual dog images, not this text-only fixture.",
                           "No VLM/LLM inference or official announcement verification is claimed."]}
    destination = ROOT / "docs" / "poster_ocr_validation.json"
    destination.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checks": checks, "elapsed_seconds": output["elapsed_seconds"], "evidence": str(destination)}, ensure_ascii=True, indent=2))
    if not all(checks.values()):
        raise SystemExit("One or more actual OCR checks failed; inspect the recorded output and retain its limitations.")


if __name__ == "__main__":
    main()
