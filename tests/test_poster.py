"""Synthetic OCR/parser contracts. No fixture is a real animal notice."""

import json
import unittest
from PIL import Image

from dog_backend.poster import analyze_poster, parse_report_fields, redact_contacts


class FakeReader:
    def readtext(self, image, **kwargs):
        assert kwargs["workers"] == 0
        return [([[1, 1], [500, 1], [500, 40], [1, 40]], "Date: 2026-11-30", 0.95),
                ([[1, 50], [500, 50], [500, 90], [1, 90]], "Location: Synthetic park", 0.92),
                ([[1, 100], [500, 100], [500, 140], [1, 140]], "Contact: 010-0000-0000", 0.91)]


class FakeDetector:
    def detect(self, image):
        return [{"box": [100, 200, 400, 500], "score": 0.9, "label": "dog"}]


class PosterTests(unittest.TestCase):
    def test_explicit_dates_and_places_require_review(self):
        result = parse_report_fields("SYNTHETIC TEST\nDate: 2026-11-30\n분실 장소: 합성 공원\n2026년 12월 1일")
        self.assertEqual(result["date_candidates"], ["2026-11-30", "2026-12-01"])
        self.assertEqual(result["place_candidates"], ["합성 공원"])
        self.assertTrue(result["review_required"])
        self.assertFalse(result["confirmed"])

    def test_invalid_or_ambiguous_dates_are_not_guessed(self):
        result = parse_report_fields("Seen 2026-02-30 and 11/30")
        self.assertEqual(result["date_candidates"], [])
        self.assertEqual(result["place_candidates"], [])

    def test_personal_contact_is_redacted_by_default(self):
        text = "SYNTHETIC contact 010-0000-0000 and mock@example.invalid"
        result = parse_report_fields(text)
        self.assertTrue(result["contact_found"])
        self.assertEqual(result["contact_count"], 2)
        self.assertNotIn("private_contacts", result)
        redacted = redact_contacts(text)
        self.assertNotIn("010-0000-0000", redacted)
        self.assertNotIn("mock@example.invalid", redacted)

    def test_private_review_is_explicit_and_never_confirms_fields(self):
        result = parse_report_fields("Contact: 010-0000-0000", include_private=True)
        self.assertEqual(result["private_contacts"]["phones"], ["010-0000-0000"])
        self.assertFalse(result["confirmed"])

    def test_parser_does_not_treat_dates_as_phones(self):
        result = parse_report_fields("2026-11-30 20261130")
        self.assertFalse(result["contact_found"])

    def test_ocr_confused_contact_is_redacted_and_requires_manual_correction(self):
        source = "Contact: 070-0000-OOOO"
        result = parse_report_fields(source, include_private=True)
        self.assertTrue(result["contact_found"])
        self.assertEqual(result["private_contacts"]["phones"], [])
        self.assertEqual(result["private_contacts"]["normalized_phone_suggestions"], ["070-0000-0000"])
        self.assertTrue(result["private_contacts"]["normalized_suggestions_require_correction"])
        self.assertNotIn("070", redact_contacts(source))

    def test_analyzer_mocks_are_marked_as_suggestions_and_no_vlm(self):
        result = analyze_poster(Image.new("RGB", (600, 600), "white"),
                                detector=FakeDetector(), ocr_reader=FakeReader())
        self.assertEqual(result["fields"]["date_candidates"], ["2026-11-30"])
        self.assertEqual(result["fields"]["place_candidates"], ["Synthetic park"])
        self.assertEqual(result["dog_regions"][0]["box"], [100, 200, 400, 500])
        self.assertNotIn("010-0000-0000", json.dumps(result))
        self.assertFalse(result["model"]["vlm"])
        self.assertTrue(result["review_required"])
        self.assertFalse(result["confirmed"])

    def test_disabled_detector_is_visible(self):
        result = analyze_poster(Image.new("RGB", (600, 600), "white"),
                                detect_dogs=False, ocr_reader=FakeReader())
        self.assertEqual(result["dog_detection"]["status"], "disabled")
        self.assertEqual(result["dog_regions"], [])


if __name__ == "__main__":
    unittest.main()
