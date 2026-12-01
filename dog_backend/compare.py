"""Measure an additional encoder and detector on the fixed original protocol.

Usage: python -m dog_backend.compare --download
Requires an already prepared 80-query/226-gallery DogFaceNet subset. Weights
are downloaded only when --download is explicitly passed; they stay out of Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .download import CACHE
from .encoder import ResNet18Encoder, open_rgb
from .enhancement import MOBILE_PATH, DETECTOR_PATH, DogDetector, MobileNetV3Encoder
from .retrieval import rank_unique_identities

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "dist" / "data"


def download_weights():
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
    provenance = []
    for target, spec in [(MOBILE_PATH, MobileNet_V3_Large_Weights.IMAGENET1K_V2),
                         (DETECTOR_PATH, SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)]:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            temporary = target.with_suffix(".part")
            with urllib.request.urlopen(spec.url, timeout=45) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024*1024):
                    stream.write(chunk)
                    if stream.tell() > 50_000_000:
                        raise RuntimeError("Optional checkpoint exceeded size limit")
            temporary.replace(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        expected_prefix = target.stem.rsplit("-", 1)[1]
        if not digest.startswith(expected_prefix):
            raise RuntimeError(f"Weight hash mismatch: {target.name}")
        provenance.append({"url": spec.url, "sha256": digest, "bytes": target.stat().st_size,
                           "weights": spec.name, "architecture_source": "torchvision 0.26.0",
                           "rights": "Torchvision source BSD-3-Clause; weights trained on ImageNet/COCO. No separate weight license inferred."})
    (CACHE / "enhancement_weights.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def evaluate(vectors, gallery, queries):
    gv, qv = vectors[:len(gallery)], vectors[len(gallery):]
    rows = []
    for query, vector in zip(queries, qv):
        ranking = rank_unique_identities(vector, gv, gallery, 5, exclude_pixel_hash=query["pixel_hash"])
        other_mask = np.array([x["identity"] != query["identity"] for x in gallery])
        negative = float((gv[other_mask] @ vector).max())
        rows.append({"query": query["id"], "identity": query["identity"],
                     "hit1": ranking[0]["identity"] == query["identity"],
                     "hit5": any(x["identity"] == query["identity"] for x in ranking),
                     "best_similarity": ranking[0]["similarity"], "leave_identity_out_similarity": negative})
    calibration, heldout = rows[:40], rows[40:]
    threshold = float(np.quantile([x["leave_identity_out_similarity"] for x in calibration], 0.95, method="higher"))
    return {"query_count": len(rows), "gallery_photo_count": len(gallery),
            "recall_at_1": sum(x["hit1"] for x in rows)/len(rows),
            "recall_at_5": sum(x["hit5"] for x in rows)/len(rows),
            "correct_at_1": sum(x["hit1"] for x in rows), "correct_at_5": sum(x["hit5"] for x in rows),
            "open_set_proxy": {"protocol": "First40 queries calibrate a 95th percentile negative threshold; remaining40 evaluated. Negatives remove every same-identity gallery photo. This is NOT independent field unknown-dog validation.",
                               "threshold": round(threshold,6), "calibration_count": len(calibration), "evaluation_count": len(heldout),
                               "unknown_false_accept_rate": sum(x["leave_identity_out_similarity"] > threshold for x in heldout)/len(heldout),
                               "known_correct_accepted_rate": sum(x["hit1"] and x["best_similarity"] > threshold for x in heldout)/len(heldout)},
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_weights()
    gallery = json.loads((CACHE / "gallery.json").read_text(encoding="utf-8"))
    queries = json.loads((CACHE / "queries.json").read_text(encoding="utf-8"))
    images = [ROOT / x["path"] for x in gallery+queries]
    output = {"measured_at_utc": datetime.now(timezone.utc).isoformat(), "runtime": platform.platform(),
              "protocol": "Unchanged seed2026 original DogFaceNet80 identities/226 gallery/80 queries. No fine tuning; no success sample selection.",
              "models": {}, "sources": ["https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.mobilenet_v3_large.html",
                                              "https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html"]}
    for name, encoder in [("resnet18_baseline", ResNet18Encoder()), ("mobilenet_v3_large", MobileNetV3Encoder())]:
        started = time.perf_counter()
        vectors = encoder.encode(images)
        output["models"][name] = {**evaluate(vectors, gallery, queries), "inference_seconds": round(time.perf_counter()-started,3)}
        np.savez_compressed(CACHE / f"{name}_comparison.npz", embeddings=vectors)
        print(name, output["models"][name]["recall_at_1"], output["models"][name]["recall_at_5"], flush=True)
    detector = DogDetector()
    detection_rows, cropped = [], []
    started = time.perf_counter()
    for record, path in zip(gallery+queries, images):
        crop, boxes = detector.crop(path)
        cropped.append(crop if crop is not None else open_rgb(path))
        detection_rows.append({"id":record["id"], "boxes":boxes, "fallback":"original aligned dog face" if crop is None else None})
    vectors = ResNet18Encoder().encode(cropped)
    output["models"]["detector_crop_resnet18"] = {**evaluate(vectors,gallery,queries),
        "inference_seconds":round(time.perf_counter()-started,3), "detected_images":sum(bool(x["boxes"]) for x in detection_rows),
        "detection_threshold":0.35, "detector":"SSDLite320 MobileNetV3 COCO_V1; whole dog, not face detector",
        "crop_policy":"Highest score dog, 8% padding. Aligned dataset only: keep original if no detection. For field notices, require explicit crop review.",
        "detection_rows":detection_rows}
    output["decision"] = "Retain ResNet18 baseline; compare measured alternatives without assuming improvement. Detector crops need user review and may fail on close-up faces. No identity probability or field no-match guarantee."
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT / "dog_model_comparison.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    (CACHE / "enhancement_comparison.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps({k:{x:v for x,v in val.items() if x not in {"rows","detection_rows"}} for k,val in output["models"].items()},indent=2),flush=True)


if __name__ == "__main__":
    main()
