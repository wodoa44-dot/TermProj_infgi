"""Make predicted polygon exports valid without changing semantic masks.

This is a separate vector-export transformation, not model training or a pixel
accuracy improvement. GEOS make_valid can split ambiguous contours. Positive
area polygon parts and their holes are retained; lines/points are discarded.
Coordinates remain in original image pixels and are clipped to pixel bounds.

Clean an already calculated manifest without running a neural model:
  python -m floorplan_backend.geometry_cleanup --manifest dist/data/floorplans.json
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import shapely
from shapely import make_valid
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("rooms", "walls", "doors", "windows", "fixtures")
METHOD = "GEOS make_valid polygon export; positive-area parts, retained holes, image-pixel bounds"
COUNT_KEYS = ("inputRegions", "outputRegions", "invalidBefore", "invalidAfter",
              "changedRegions", "splitRegions", "additionalPolygonParts",
              "droppedRegions", "discardedNonPolygonParts", "discardedZeroAreaParts",
              "invalidCoordinateRegions", "clippedRegions", "areaMetadataUpdatedRegions")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def source_hashes():
    """Canonical LF hashes cover this cleanup and its two application sites."""
    names = ("geometry_cleanup.py", "recognition_service.py", "build_recognition_demo.py")
    return {"floorplan_backend/" + name:
            sha256_bytes((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
            for name in names}


def _json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _geometry_hash(sample):
    regions = {group: sample.get(group, []) for group in GROUPS}
    return sha256_bytes(json.dumps(regions, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode("utf-8"))


def _ring(value):
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError("A polygon ring needs at least three coordinate pairs")
    result = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("A polygon coordinate must be an x/y pair")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in point):
            raise ValueError("Polygon coordinates must be finite numbers")
        try:
            if any(not math.isfinite(v) for v in point):
                raise ValueError("Polygon coordinates must be finite numbers")
            result.append(tuple(float(v) for v in point))
        except OverflowError as error:
            raise ValueError("Polygon coordinate exceeds finite numeric range") from error
    return result


def _polygon_parts(geometry, counts):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        if geometry.area > 0:
            return [geometry]
        counts["discardedZeroAreaParts"] += 1
        return []
    if hasattr(geometry, "geoms"):
        return [part for child in geometry.geoms for part in _polygon_parts(child, counts)]
    counts["discardedNonPolygonParts"] += 1
    return []


def _coordinates(ring):
    # GeoJSON-style closing duplicates are unnecessary for the existing UI.
    return [[int(x) if float(x).is_integer() else float(x),
             int(y) if float(y).is_integer() else float(y)]
            for x, y in list(ring.coords)[:-1]]


def _unique_id(base, reserved):
    candidate = base
    suffix = 2
    while candidate in reserved:
        candidate = f"{base}-{suffix}"
        suffix += 1
    reserved.add(candidate)
    return candidate


def cleanup_sample(sample):
    """Return a cleaned copy and an explicit topology-only transformation report.

    Singleton regions keep their original IDs. Split IDs append deterministic
    part suffixes, avoiding every existing ID. Duplicate original IDs are
    rejected rather than silently assigning ambiguous room references.
    areaPixels remains exterior area; netAreaPixels subtracts interior holes.
    """
    cleaned = deepcopy(sample)
    image_size = sample.get("imageSize", {})
    width, height = image_size.get("width"), image_size.get("height")
    if any(type(v) is not int or v < 2 for v in (width, height)):
        raise ValueError("Geometry cleanup requires integer image width/height of at least two pixels")
    bounds = box(0, 0, width - 1, height - 1)
    identifiers = [region["id"] for group in GROUPS for region in sample.get(group, []) if "id" in region]
    if any(not isinstance(value, str) or not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Original region IDs must be nonempty unique strings")
    reserved = set(identifiers)
    hashes = source_hashes()
    previous = sample.get("geometryCleanup")
    # A second application must preserve the first operation's audit record.
    try:
        current_hash = _geometry_hash(sample)
    except ValueError:
        # Non-finite input rings are explicitly dropped below; hash their raw
        # JSON representation only for diagnosis, never as output geometry.
        current_hash = sha256_bytes(json.dumps({g: sample.get(g, []) for g in GROUPS},
                                               sort_keys=True).encode("utf-8"))
    if isinstance(previous, dict) and previous.get("sourceSha256") == hashes and previous.get("outputGeometrySha256") == current_hash:
        return cleaned, {**deepcopy(previous), "alreadyCleaned": True}
    counts = {key: 0 for key in COUNT_KEYS}
    changes = []
    for group in GROUPS:
        if group not in sample:
            continue
        output = []
        for index, region in enumerate(sample[group]):
            counts["inputRegions"] += 1
            entry = {"group": group, "index": index, "originalId": region.get("id")}
            part_counts = {"discardedNonPolygonParts": 0, "discardedZeroAreaParts": 0}
            try:
                holes = region.get("holes", [])
                if not isinstance(holes, list):
                    raise ValueError("Polygon holes must be a list of rings")
                shape = Polygon(_ring(region["polygon"]), [_ring(hole) for hole in holes])
            except (ValueError, TypeError, KeyError, GEOSException) as error:
                counts["invalidBefore"] += 1
                counts["invalidCoordinateRegions"] += 1
                counts["changedRegions"] += 1
                counts["droppedRegions"] += 1
                changes.append({**entry, "action": "dropped", "reason": str(error), "outputIds": []})
                continue
            invalid = not shape.is_valid
            counts["invalidBefore"] += int(invalid)
            repaired = make_valid(shape) if invalid else shape
            clipped = not bounds.covers(repaired)
            if clipped:
                repaired = repaired.intersection(bounds)
                counts["clippedRegions"] += 1
            parts = _polygon_parts(repaired, part_counts)
            # GEOS collection extraction does not simplify or fill holes.
            parts.sort(key=lambda part: (-part.area, part.bounds, part.wkb_hex))
            for key in part_counts:
                counts[key] += part_counts[key]
            changed = invalid or clipped or len(parts) != 1
            counts["changedRegions"] += int(changed)
            if not parts:
                counts["droppedRegions"] += 1
            if len(parts) > 1:
                counts["splitRegions"] += 1
                counts["additionalPolygonParts"] += len(parts) - 1
            output_ids = []
            for number, part in enumerate(parts, 1):
                if not part.is_valid or part.area <= 0:
                    raise ValueError("GEOS cleanup unexpectedly returned an invalid polygon")
                result = deepcopy(region)
                if changed:
                    result["polygon"] = _coordinates(part.exterior)
                    result["holes"] = [_coordinates(hole) for hole in part.interiors]
                    if "meanModelProbability" in result:
                        result["sourceMeanModelProbability"] = result.pop("meanModelProbability")
                        result["meanModelProbabilityScope"] = "Original semantic region; confidence was not recomputed for this repaired/clipped polygon part"
                if len(parts) > 1:
                    base = region.get("id", f"{group}-{index + 1}")
                    result["id"] = _unique_id(f"{base}--part-{number}", reserved)
                area = round(Polygon(part.exterior).area, 1)
                net_area = round(part.area, 6)
                if result.get("areaPixels") != area or result.get("netAreaPixels") != net_area:
                    counts["areaMetadataUpdatedRegions"] += 1
                result["areaPixels"], result["netAreaPixels"] = area, net_area
                output.append(result)
                output_ids.append(result.get("id"))
            counts["outputRegions"] += len(parts)
            if changed:
                changes.append({**entry, "action": "split" if len(parts) > 1 else "repaired" if parts else "dropped",
                                "invalidBefore": invalid, "clippedToImage": clipped,
                                "inputHoles": len(region.get("holes", [])),
                                "outputHoles": sum(len(part.interiors) for part in parts),
                                "polygonParts": len(parts), **part_counts, "outputIds": output_ids})
        cleaned[group] = output
    report = {"method": METHOD, "shapelyVersion": shapely.__version__,
              "sourceSha256": hashes, "inputGeometrySha256": current_hash,
              "outputGeometrySha256": _geometry_hash(cleaned), "counts": counts,
              "regionChanges": changes,
              "scope": "Vector topology only; masks, probabilities, pixel metrics and physical scale are unchanged. Split contours remain uncertain model predictions."}
    cleaned["geometryCleanup"] = deepcopy(report)
    return cleaned, report


def cleanup_manifest(manifest_path, report_path, demo_refresh_path):
    """Apply once; preserve the existing inference report and reject overwrites."""
    manifest_path, report_path, demo_refresh_path = map(Path, (manifest_path, report_path, demo_refresh_path))
    before_bytes = manifest_path.read_bytes()
    before_hash = sha256_bytes(before_bytes)
    manifest = json.loads(before_bytes)
    refresh_bytes = demo_refresh_path.read_bytes()
    refresh = json.loads(refresh_bytes)
    refresh_hash = sha256_bytes(refresh_bytes)
    cleaned = deepcopy(manifest)
    cleaned["samples"], samples = [], []
    for sample in manifest["samples"]:
        result, report = cleanup_sample(sample)
        cleaned["samples"].append(result)
        samples.append({"id": sample["id"], **report})
    if cleaned == manifest:
        after_bytes = before_bytes
    else:
        after_bytes = _json_bytes(cleaned)
    after_hash = sha256_bytes(after_bytes)
    if report_path.exists():
        previous = json.loads(report_path.read_bytes())
        if previous.get("afterManifestSha256") == before_hash == after_hash and previous.get("demoRefreshSha256") == refresh_hash and previous.get("beforeManifestSha256") == refresh.get("refreshedManifestSha256") and previous.get("sourceSha256") == source_hashes():
            return previous
        raise FileExistsError("Geometry cleanup report is frozen; refusing to overwrite changed provenance")
    if refresh.get("refreshedManifestSha256") != before_hash:
        raise ValueError("Pre-cleanup manifest does not match the frozen demo_refresh report")
    totals = {key: sum(sample["counts"][key] for sample in samples) for key in COUNT_KEYS}
    report = {"schemaVersion": 1, "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "method": METHOD, "sourceSha256": source_hashes(),
              "beforeManifestSha256": before_hash, "afterManifestSha256": after_hash,
              "demoRefreshSha256": refresh_hash,
              "demoRefreshRefreshedManifestSha256": refresh["refreshedManifestSha256"],
              "counts": totals, "samples": samples,
              "scope": "Post-inference vector cleanup only. The frozen demo_refresh, masks, profile and pixel evaluations were not modified."}
    report_bytes = _json_bytes(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if after_bytes != before_bytes:
            manifest_path.write_bytes(after_bytes)
        report_path.write_bytes(report_bytes)
    except OSError:
        manifest_path.write_bytes(before_bytes)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dist/data/floorplans.json")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/conservative_improvement/geometry_cleanup.json")
    parser.add_argument("--demo-refresh", type=Path, default=ROOT / "docs/conservative_improvement/demo_refresh.json")
    args = parser.parse_args()
    report = cleanup_manifest(args.manifest, args.report, args.demo_refresh)
    print(json.dumps({"counts": report["counts"], "beforeManifestSha256": report["beforeManifestSha256"],
                      "afterManifestSha256": report["afterManifestSha256"]}, indent=2))


if __name__ == "__main__":
    main()
