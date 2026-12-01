"""Official APMS API adapter. No data or weights download at import time.

The checked-in official Swagger documents establish the contract. Contract
fixtures are NOT real announcements. A successful authorized request is still
required to validate live records, image hosting and account quotas.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ENDPOINTS = {
    "rescue": "https://apis.data.go.kr/1543061/abandonmentPublicService_v2/abandonmentPublic_v2",
    "loss": "https://apis.data.go.kr/1543061/lossInfoService/lossInfo",
}
DOCUMENTATION = {
    "rescue": "https://www.data.go.kr/data/15098931/openapi.do",
    "loss": "https://www.data.go.kr/data/15141910/openapi.do",
}
DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache" / "public_animals"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_BYTES = 12 * 1024 * 1024


class PublicAPIError(RuntimeError):
    """Actionable, sanitized failure that never contains a credential URL."""


class MissingAPIKey(PublicAPIError):
    pass


def validate_date(value: str) -> str:
    compact = str(value).replace("-", "")
    if not re.fullmatch(r"\d{8}", compact):
        raise ValueError("Dates must be YYYY-MM-DD or YYYYMMDD.")
    datetime.strptime(compact, "%Y%m%d")
    return compact


def request_parameters(kind: str, start_date: str, end_date: str, *,
                       region: str = "", district: str = "", breed: str = "",
                       page: int = 1, page_size: int = 100) -> dict:
    if kind not in ENDPOINTS:
        raise ValueError("Choose rescue for owner search or loss for finder search.")
    start, end = validate_date(start_date), validate_date(end_date)
    if start > end:
        raise ValueError("The start date must not follow the end date.")
    if not 1 <= page <= 10000 or not 1 <= page_size <= 1000:
        raise ValueError("Page must be 1–10000; page size must be 1–1000.")
    params = {"bgnde": start, "ended" if kind == "loss" else "endde": end,
              "upkind": "417000", "pageNo": page, "numOfRows": page_size, "_type": "json"}
    for name, value in [("upr_cd", region), ("org_cd", district), ("kind", breed)]:
        if value:
            if not re.fullmatch(r"\d{1,12}", str(value)):
                raise ValueError("Region, district and breed filters require official numeric codes.")
            params[name] = str(value)
    return params


def _xml_object(node):
    if not len(node):
        return node.text or ""
    result = {}
    for child in node:
        key = child.tag.rsplit("}", 1)[-1]
        value = _xml_object(child)
        if key in result:
            if not isinstance(result[key], list):
                result[key] = [result[key]]
            result[key].append(value)
        else:
            result[key] = value
    return result


def parse_response(payload: bytes | str | dict) -> tuple[list[dict], int]:
    """Handle JSON/XML, singleton item objects, empty pages and gateway errors."""
    if isinstance(payload, (bytes, str)):
        text = payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload
        try:
            data = json.loads(text)
        except ValueError:
            if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
                raise PublicAPIError("The API returned an unsupported XML document.")
            try:
                root = ET.fromstring(text)
                data = {root.tag.rsplit("}", 1)[-1]: _xml_object(root)}
            except ET.ParseError as exc:
                raise PublicAPIError("The API returned neither its documented JSON nor XML format.") from exc
    else:
        data = payload
    if not isinstance(data, dict):
        raise PublicAPIError("The API returned an unexpected response shape.")
    gateway = data.get("OpenAPI_ServiceResponse", {}).get("cmmMsgHeader", {})
    if gateway:
        code = str(gateway.get("returnReasonCode", "unknown"))[:12]
        raise PublicAPIError(f"Official API authentication/gateway failure (code {code}). Check the approved service key and account quota.")
    response = data.get("response", data)
    if not isinstance(response, dict) or not isinstance(response.get("header"), dict):
        raise PublicAPIError("The documented API response header is missing.")
    header = response["header"]
    code = str(header.get("resultCode", ""))
    if code not in {"00", "0000", "0"}:
        safe_code = re.sub(r"[^A-Za-z0-9_]", "", code)[:24] or "unknown"
        raise PublicAPIError(f"Official API rejected the request (code {safe_code}). Check the service key, filters and quota.")
    body = response.get("body") or {}
    if not isinstance(body, dict):
        raise PublicAPIError("The documented API response body is missing.")
    items = body.get("items") or {}
    if not isinstance(items, dict):
        raise PublicAPIError("The API returned a malformed items container.")
    records = items.get("item", [])
    if isinstance(records, dict):
        records = [records]
    if records in (None, ""):
        records = []
    if not isinstance(records, list) or any(not isinstance(x, dict) for x in records):
        raise PublicAPIError("The API returned malformed announcement items.")
    try:
        total = int(body.get("totalCount", len(records)))
    except (ValueError, TypeError) as exc:
        raise PublicAPIError("The API returned an invalid total count.") from exc
    if total < 0:
        raise PublicAPIError("The API returned a negative total count.")
    return records, total


def _text(value) -> str | None:
    if value in (None, ""):
        return None
    return str(value)[:4000]


def _http_url(value) -> str | None:
    if not value:
        return None
    parsed = urllib.parse.urlsplit(str(value))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return None
    return str(value)


def normalize_record(kind: str, item: dict) -> dict:
    """Map only documented fields; exclude names, RFID and private contact data.

    happenDt is a receipt date, NOT a verified finding time. The schema supplies
    no detail-page URL, so source_url is the official API documentation, clearly
    distinguished from an unavailable original announcement URL.
    """
    if kind not in ENDPOINTS:
        raise ValueError("Unknown announcement source.")
    images = [item.get(f"popfile{i}") for i in range(1, 9)] if kind == "rescue" else [item.get("popfile")]
    images = list(dict.fromkeys(url for value in images if (url := _http_url(value))))
    identity = item.get("desertionNo") if kind == "rescue" else None
    fingerprint = [kind, item.get("happenDt"), item.get("happenAddr"), item.get("happenPlace"),
                   item.get("kindCd"), item.get("specialMark"), images]
    record_id = str(identity) if identity else hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False).encode()).hexdigest()[:24]
    record = {
        "id": f"{kind}-{record_id}", "source": "APMS", "source_kind": kind,
        "source_url": DOCUMENTATION[kind], "original_notice_url": None,
        "original_notice_url_note": "The official response schema does not provide a detail URL. Look up the notice on the official portal.",
        "official_portal_url": "https://www.animal.go.kr/",
        "notice_number": _text(item.get("noticeNo")) if kind == "rescue" else None,
        "receipt_date": _text(item.get("happenDt")), "found_at": None,
        "date_note": "Receipt date from happenDt; exact finding/loss time is not supplied.",
        "place": _text(item.get("happenPlace")) if kind == "rescue" else _text(item.get("happenAddr")),
        "place_detail": _text(item.get("happenAddrDtl")) if kind == "loss" else None,
        "nearby_landmark": _text(item.get("happenPlace")) if kind == "loss" else None,
        "region": _text(item.get("orgNm")), "images": images, "image": images[0] if images else None,
        "breed": _text(item.get("kindFullNm") or item.get("kindNm") or item.get("kindCd")),
        "color": _text(item.get("colorCd")), "sex": _text(item.get("sexCd")),
        "age": _text(item.get("age")), "description": _text(item.get("specialMark")),
        "shelter_name": _text(item.get("careNm")) if kind == "rescue" else None,
        "shelter_phone": _text(item.get("careTel")) if kind == "rescue" else None,
        "shelter_address": _text(item.get("careAddr")) if kind == "rescue" else None,
        "status": _text(item.get("processState")) if kind == "rescue" else None,
        "notice_start": _text(item.get("noticeSdt")) if kind == "rescue" else None,
        "notice_end": _text(item.get("noticeEdt")) if kind == "rescue" else None,
        "reporter_contact_available": bool(item.get("callTel")) if kind == "loss" else False,
        "contact_note": "Personal reporter contact/name and RFID are excluded; use the official portal." if kind == "loss" else "Public shelter contact supplied by the official API.",
        "synthetic": False,
    }
    return record


class PublicAnimalClient:
    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE, *, ttl_seconds: int = 3600,
                 timeout: int = 20, opener=None):
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = ttl_seconds
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def status(self) -> dict:
        return {"rescue_key_configured": bool(os.environ.get("APMS_RESCUE_SERVICE_KEY") or os.environ.get("APMS_SERVICE_KEY")),
                "loss_key_configured": bool(os.environ.get("APMS_LOSS_SERVICE_KEY") or os.environ.get("APMS_SERVICE_KEY")),
                "authenticated_validation": "Not established by configuration alone.",
                "documentation": DOCUMENTATION, "cache_ttl_seconds": self.ttl_seconds}

    def query(self, kind: str, start_date: str, end_date: str, *, region: str = "",
              district: str = "", breed: str = "", page_size: int = 100,
              max_pages: int = 3, force_refresh: bool = False) -> dict:
        if not 1 <= max_pages <= 10:
            raise ValueError("Request 1–10 pages at a time.")
        params = request_parameters(kind, start_date, end_date, region=region, district=district,
                                    breed=breed, page_size=page_size)
        key = os.environ.get(f"APMS_{kind.upper()}_SERVICE_KEY") or os.environ.get("APMS_SERVICE_KEY")
        if not key:
            raise MissingAPIKey("Set APMS_SERVICE_KEY (or the source-specific APMS_RESCUE_SERVICE_KEY/APMS_LOSS_SERVICE_KEY) on the server after approval at data.go.kr. No authenticated announcement data has been fetched.")
        cache_id = hashlib.sha256(json.dumps([kind, params, max_pages], sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{cache_id}.json"
        if not force_refresh and path.is_file() and time.time() - path.stat().st_mtime < self.ttl_seconds:
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
                result["cache_hit"] = True
                return result
            except (OSError, ValueError):
                pass
        records, seen, total = [], set(), 0
        pages_fetched = 0
        for page in range(1, max_pages + 1):
            request_params = {**params, "pageNo": page, "serviceKey": urllib.parse.unquote(key.strip())}
            request = urllib.request.Request(ENDPOINTS[kind] + "?" + urllib.parse.urlencode(request_params),
                                             headers={"Accept": "application/json", "User-Agent": "EF2039-Fieldwork/1.0"})
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    payload = response.read(MAX_RESPONSE_BYTES + 1)
                if len(payload) > MAX_RESPONSE_BYTES:
                    raise PublicAPIError("The official API response exceeded the configured size limit.")
                items, total = parse_response(payload)
            except urllib.error.HTTPError as exc:
                raise PublicAPIError(f"Official API returned HTTP {exc.code}. Check the approved service key and quota.") from None
            except (urllib.error.URLError, TimeoutError, OSError):
                raise PublicAPIError("The official API could not be reached. Check the network and try again.") from None
            pages_fetched += 1
            for item in items:
                normalized = normalize_record(kind, item)
                if normalized["id"] not in seen:
                    records.append(normalized)
                    seen.add(normalized["id"])
            if not items or page * page_size >= total:
                break
        result = {"source": "APMS", "source_kind": kind, "authenticated_request_succeeded": True,
                  "fetched_at": datetime.now(timezone.utc).isoformat(), "cache_hit": False,
                  "records": records, "total_count": total, "pages_fetched": pages_fetched,
                  "coverage_note": "Only the requested pages/date/region filters were fetched; this is not a national exhaustive index.",
                  "has_more": pages_fetched * page_size < total, "filters": params,
                  "documentation": DOCUMENTATION[kind], "license_label": "Unrestricted use (official portal label)",
                  "live_validation_note": "This response verifies metadata retrieval only; image download and retrieval quality require separate checks."}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        return result


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def permitted_image_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        return (parsed.scheme in {"http", "https"} and not parsed.username and not parsed.password
                and parsed.port in {None, 80, 443}
                and (host == "animal.go.kr" or host.endswith(".animal.go.kr")))
    except (ValueError, TypeError):
        return False


def download_public_image(url: str, cache_dir: str | Path = DEFAULT_CACHE / "images", *,
                          timeout: int = 20, ttl_seconds: int = 86400) -> Path:
    """Cache re-encoded official-host photos, bounded and without EXIF metadata.

    No arbitrary image proxy: only animal.go.kr and its subdomains are allowed,
    including after each redirect. Hosts not yet observed in authenticated data
    fail explicitly rather than broadening the network allowlist silently.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not permitted_image_url(url):
        raise PublicAPIError("Photo host is outside the official animal.go.kr allowlist. Verify the source before extending it.")
    folder = Path(cache_dir)
    filename = hashlib.sha256(url.encode()).hexdigest() + ".jpg"
    path = folder / filename
    if path.is_file() and time.time() - path.stat().st_mtime < ttl_seconds:
        return path
    current = url
    opener = urllib.request.build_opener(_NoRedirect)
    payload = None
    for _ in range(4):
        if not permitted_image_url(current):
            raise PublicAPIError("The official photo redirected to an unapproved host.")
        try:
            with opener.open(urllib.request.Request(current, headers={"User-Agent": "EF2039-Fieldwork/1.0"}), timeout=timeout) as response:
                payload = response.read(MAX_IMAGE_BYTES + 1)
            break
        except urllib.error.HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308} and exc.headers.get("Location"):
                current = urllib.parse.urljoin(current, exc.headers["Location"])
                continue
            raise PublicAPIError(f"Official photo download returned HTTP {exc.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise PublicAPIError("The official photo could not be downloaded.") from None
    if payload is None or len(payload) > MAX_IMAGE_BYTES:
        raise PublicAPIError("Photo download exceeded its redirect or byte limit.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.width * image.height > 30_000_000:
                raise PublicAPIError("Official photo exceeds the 30-megapixel limit.")
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            normalized.thumbnail((1600, 1600))
            folder.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            normalized.save(temporary, format="JPEG", quality=90)
            temporary.replace(path)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise PublicAPIError("The official image could not be safely decoded.") from None
    return path


def prune_cache(cache_dir: str | Path = DEFAULT_CACHE, *, max_age_seconds: int = 7 * 86400) -> int:
    """Delete expired adapter-owned cache files without traversing links."""
    root = Path(cache_dir).resolve()
    removed = 0
    if not root.exists():
        return removed
    for entry in root.rglob("*"):
        if entry.is_symlink() or not entry.is_file() or entry.suffix not in {".json", ".jpg", ".tmp"}:
            continue
        if not entry.resolve().is_relative_to(root):
            continue
        if time.time() - entry.stat().st_mtime > max_age_seconds:
            entry.unlink()
            removed += 1
    return removed
