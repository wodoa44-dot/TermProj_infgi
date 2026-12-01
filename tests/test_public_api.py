"""Contract MOCKS only: no fixture below is a real animal announcement.

Run without third-party test dependencies: python -m unittest tests.test_public_api
"""

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

from dog_backend.public_api import (MissingAPIKey, PublicAPIError, PublicAnimalClient,
                                    normalize_record, parse_response,
                                    permitted_image_url, request_parameters)

ROOT = Path(__file__).resolve().parents[1]


def fixture(items, total=None):
    """Synthetic contract fixture, never exported to the application gallery."""
    return {"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE"},
                         "body": {"items": {"item": items}, "totalCount": total if total is not None else len(items)}}}


class FakeResponse(io.BytesIO):
    status = 200


class PublicAPIContractTests(unittest.TestCase):
    def test_official_loss_parameter_spelling_and_numeric_filters(self):
        params = request_parameters("loss", "2026-11-01", "2026-12-01", region="6110000")
        self.assertEqual(params["ended"], "20261201")
        self.assertNotIn("endde", params)
        self.assertEqual(params["upkind"], "417000")
        self.assertEqual(params["upr_cd"], "6110000")
        self.assertEqual(request_parameters("rescue", "20261101", "20261201")["endde"], "20261201")

    def test_invalid_dates_filters_and_request_bounds(self):
        for args, kwargs in [(("loss", "20260230", "20260301"), {}),
                             (("loss", "20261201", "20261101"), {}),
                             (("rescue", "20261101", "20261201"), {"page_size": 1001}),
                             (("rescue", "20261101", "20261201"), {"region": "Seoul"}),
                             (("fake", "20261101", "20261201"), {})]:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                request_parameters(*args, **kwargs)

    def test_json_singleton_and_empty_page(self):
        items, count = parse_response(fixture({"desertionNo": "MOCK-ONLY"}, 1))
        self.assertEqual(items, [{"desertionNo": "MOCK-ONLY"}])
        self.assertEqual(count, 1)
        self.assertEqual(parse_response({"response": {"header": {"resultCode": "00"},
                                                       "body": {"items": "", "totalCount": "0"}}}), ([], 0))

    def test_xml_singleton_and_multiple_items(self):
        source = b'<response><header><resultCode>00</resultCode></header><body><items><item><popfile>MOCK</popfile></item></items><totalCount>1</totalCount></body></response>'
        self.assertEqual(parse_response(source), ([{"popfile": "MOCK"}], 1))
        source = source.replace(b'</item>', b'</item><item><popfile>SECOND-MOCK</popfile></item>', 1).replace(b'>1<', b'>2<')
        self.assertEqual(len(parse_response(source)[0]), 2)

    def test_real_recorded_no_key_gateway_response_rejected(self):
        probe = json.loads((ROOT / "docs/api_sources/unauthenticated_probe.json").read_text(encoding="utf-8"))
        for value in probe["results"].values():
            self.assertEqual(value["http_status"], 401)
            with self.assertRaises(PublicAPIError):
                parse_response(value["body"])

    def test_errors_are_never_converted_into_empty_success(self):
        for data in [b'<!DOCTYPE r [<!ENTITY x "payload">]><r>&x;</r>', b'<html>bad gateway</html>',
                     {"response": {"header": {"resultCode": "30"}}}, {"unexpected": "data"}]:
            with self.subTest(data=data), self.assertRaises(PublicAPIError):
                parse_response(data)

    def test_malformed_items_do_not_silently_become_empty_results(self):
        data = fixture([], 0)
        data["response"]["body"]["items"] = "unexpected text"
        with self.assertRaises(PublicAPIError):
            parse_response(data)
        data["response"]["body"]["items"] = {}
        data["response"]["body"]["totalCount"] = -1
        with self.assertRaises(PublicAPIError):
            parse_response(data)

    def test_official_schema_documents_every_mapping(self):
        for kind, operation in [("rescue", "abandonmentPublic_v2"), ("loss", "lossInfo")]:
            spec = json.loads((ROOT / f"docs/api_sources/{kind}_official_swagger.json").read_text(encoding="utf-8"))
            fields = spec["paths"]["/" + operation]["get"]["responses"]["200"]["schema"]["properties"]["body"]["properties"]["items"]["properties"]["item"]["properties"]
            required = {"happenDt", "happenPlace", "kindCd", "specialMark"}
            required |= {"popfile1", "desertionNo", "careTel", "careNm"} if kind == "rescue" else {"popfile", "happenAddr", "happenAddrDtl", "callName", "callTel"}
            self.assertTrue(required <= fields.keys())
            self.assertFalse(any("url" in key.lower() for key in fields))
            params = {p["name"] for p in spec["paths"]["/" + operation]["parameters"]}
            self.assertIn("ended" if kind == "loss" else "endde", params)

    def test_rescue_v2_photos_and_receipt_date_without_invented_time(self):
        item = {"desertionNo": "MOCK-ID", "popfile1": "https://www.animal.go.kr/mock-only-1.jpg",
                "popfile2": "https://www.animal.go.kr/mock-only-2.jpg", "happenDt": "20261201", "careTel": "MOCK SHELTER CONTACT"}
        record = normalize_record("rescue", item)
        self.assertEqual(len(record["images"]), 2)
        self.assertEqual(record["receipt_date"], "20261201")
        self.assertIsNone(record["found_at"])
        self.assertIsNone(record["original_notice_url"])
        self.assertEqual(record["shelter_phone"], "MOCK SHELTER CONTACT")

    def test_loss_personal_fields_never_exported_or_used_as_identifier(self):
        item = {"rfidCd": "PRIVATE-RFID", "callName": "PRIVATE-NAME", "callTel": "PRIVATE-PHONE",
                "popfile": "https://www.animal.go.kr/mock-only.jpg", "happenAddr": "MOCK PLACE"}
        record = normalize_record("loss", item)
        encoded = json.dumps(record)
        self.assertNotIn("PRIVATE-", encoded)
        self.assertTrue(record["reporter_contact_available"])
        self.assertEqual(record["id"], normalize_record("loss", {**item, "callName": "OTHER"})["id"])

    def test_missing_key_does_not_make_a_request(self):
        def forbidden(*args, **kwargs):
            self.fail("A request must not run without a key")
        with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(MissingAPIKey):
                PublicAnimalClient(folder, opener=forbidden).query("rescue", "20261101", "20261201")

    def test_pagination_cache_and_encoded_key_are_bounded(self):
        requests = []

        def opener(request, **kwargs):
            params = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
            requests.append(params)
            self.assertEqual(params["serviceKey"], ["MOCK+KEY="])
            self.assertEqual(kwargs["timeout"], 20)
            body = fixture([{"desertionNo": "MOCK-" + params["pageNo"][0]}], 5)
            return FakeResponse(json.dumps(body).encode())

        with patch.dict(os.environ, {"APMS_SERVICE_KEY": "MOCK%2BKEY%3D"}, clear=True), tempfile.TemporaryDirectory() as folder:
            client = PublicAnimalClient(folder, opener=opener)
            result = client.query("rescue", "20261101", "20261201", page_size=1, max_pages=2)
            self.assertEqual(len(requests), 2)
            self.assertTrue(result["has_more"])
            self.assertEqual(len(result["records"]), 2)
            cached = client.query("rescue", "20261101", "20261201", page_size=1, max_pages=2)
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(len(requests), 2)
            self.assertNotIn("MOCK+KEY", "".join(p.read_text() for p in Path(folder).glob("*.json")))

    def test_http_error_does_not_expose_key_url(self):
        def opener(request, **kwargs):
            raise urllib.error.HTTPError(request.full_url, 401, "Rejected MOCK-SECRET", {}, None)
        with patch.dict(os.environ, {"APMS_SERVICE_KEY": "MOCK-SECRET"}, clear=True), tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(PublicAPIError) as caught:
                PublicAnimalClient(folder, opener=opener).query("loss", "20261101", "20261201")
            self.assertNotIn("MOCK-SECRET", str(caught.exception))

    def test_untrusted_photo_urls_cannot_be_proxied(self):
        for bad in ["file:///private", "http://localhost/a", "http://127.0.0.1/a", "https://animal.go.kr.evil.example/a",
                    "https://animal.go.kr@127.0.0.1/a", "https://user:password@animal.go.kr/a", "https://animal.go.kr:9000/a"]:
            self.assertFalse(permitted_image_url(bad), bad)
        self.assertTrue(permitted_image_url("https://www.animal.go.kr/a.jpg"))


if __name__ == "__main__":
    unittest.main()
