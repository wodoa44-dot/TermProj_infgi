"""Create a labelled DogFaceNet gallery, run real inference, and export the demo.

Run from the repository root after ``python -m dog_backend.download``:
    python -m dog_backend.prepare --identities 80 --photos-per-identity 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from .download import CACHE, DATA_NAME, RECORD_URL, WEIGHTS_URL
from .encoder import ResNet18Encoder, open_rgb, pixel_hash
from .retrieval import rank_unique_identities

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DATASET_PAGE = "https://zenodo.org/records/12578449"
DATASET_CODE = "https://github.com/GuillaumeMougeot/DogFaceNet"


def heldout_identities(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return {line.strip().replace("\\", "/").rstrip("/").split("/")[-1] for line in lines if line.strip()}


def select_photos(identity_limit: int, photos_per_identity: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    archive_path = CACHE / "data" / DATA_NAME
    split_path = CACHE / "data" / "classes_test.txt"
    if not archive_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("Official aligned archive and test split are required. Run dog_backend.download.")
    test_ids = heldout_identities(split_path)
    groups: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            p = PurePosixPath(member.filename)
            if member.is_dir() or p.is_absolute() or ".." in p.parts or "__MACOSX" in p.parts:
                continue
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or len(p.parts) < 2:
                continue
            identity = p.parts[-2]
            if identity in test_ids:
                groups[identity].append(member.filename)
        candidates = sorted(identity for identity, members in groups.items() if len(members) >= 2)
        random.Random(seed).shuffle(candidates)
        if len(candidates) < 5:
            raise RuntimeError(f"Only {len(candidates)} identities matched official split. Check archive/split format.")
        gallery, queries, selected_ids = [], [], []
        seen_hashes: set[str] = set()
        duplicates_skipped = 0
        for identity in candidates:
            if len(selected_ids) >= identity_limit:
                break
            members = sorted(groups[identity])
            local_seed = int(hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()[:8], 16)
            random.Random(local_seed).shuffle(members)
            records = []
            local_hashes = set()
            for member in members:
                p = PurePosixPath(member)
                photo_id = "dog-" + identity + "-" + hashlib.sha256(member.encode()).hexdigest()[:10]
                destination = CACHE / "photos" / (photo_id + p.suffix.lower())
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.write_bytes(archive.read(member))
                image_hash = pixel_hash(open_rgb(destination))
                if image_hash in seen_hashes or image_hash in local_hashes:
                    duplicates_skipped += 1
                    continue
                local_hashes.add(image_hash)
                records.append({
                    "id": photo_id, "identity": identity,
                    "path": str(destination.relative_to(ROOT)),
                    "archive_member": member,
                    "pixel_hash": image_hash,
                    "image": f"data/dog_images/{destination.name}",
                    "label": f"DogFaceNet identity {identity}",
                })
                if len(records) >= photos_per_identity:
                    break
            if len(records) < 2:
                continue
            seen_hashes.update(local_hashes)
            selected_ids.append(identity)
            queries.append(records[0])
            gallery.extend(records[1:])
    return gallery, queries, {
        "dataset": "DogFaceNet_224resized",
        "source": DATASET_PAGE,
        "identity_split": "Published DogFaceNet test identities only",
        "seed": seed,
        "available_test_identities": len(candidates),
        "selected_identities": selected_ids,
        "query_count": len(queries),
        "gallery_photo_count": len(gallery),
        "max_photos_per_identity": photos_per_identity,
        "exact_pixel_duplicates_skipped": duplicates_skipped,
        "query_policy": "One deterministic random photo per identity; other distinct photos enter the gallery",
        "negative_policy": "Every other selected identity is a negative candidate",
    }


def prepare(identity_limit: int = 80, photos_per_identity: int = 4,
            seed: int = 2026, demo_samples: int = 12, demo_top_k: int = 20) -> dict:
    if identity_limit < 5 or photos_per_identity < 2:
        raise ValueError("Need at least five identities and two photos per identity")
    if not 5 <= demo_top_k <= 50:
        raise ValueError("demo_top_k must be between 5 and 50 so Recall@5 remains defined")
    started = time.perf_counter()
    gallery, queries, protocol = select_photos(identity_limit, photos_per_identity, seed)
    print(f"Selected {len(queries)} held-out identities, {len(gallery)} gallery photos, {len(queries)} query photos", flush=True)
    encoder = ResNet18Encoder()
    records = gallery + queries
    vectors = encoder.encode([ROOT / record["path"] for record in records])
    gallery_vectors, query_vectors = vectors[:len(gallery)], vectors[len(gallery):]
    inference_seconds = time.perf_counter() - started
    np.savez_compressed(CACHE / "gallery.npz", embeddings=gallery_vectors)
    (CACHE / "gallery.json").write_text(json.dumps(gallery, indent=2), encoding="utf-8")
    (CACHE / "queries.json").write_text(json.dumps(queries, indent=2), encoding="utf-8")
    all_results, hits1, hits5 = {}, 0, 0
    for query, vector in zip(queries, query_vectors):
        matches = rank_unique_identities(vector, gallery_vectors, gallery, demo_top_k,
                                         exclude_pixel_hash=query["pixel_hash"], exclude_id=query["id"])
        all_results[query["id"]] = matches
        hits1 += bool(matches and matches[0]["identity"] == query["identity"])
        hits5 += any(match["identity"] == query["identity"] for match in matches[:5])
    n = len(queries)
    evaluation = {
        "metric": "Recall@5", "value": round(hits5 / n, 6),
        "note": f"{hits5}/{n} query dogs retrieved in the top five identities; closed-set subset of the published test split. Same photos and exact pixel duplicates excluded.",
        "recall_at_1": round(hits1 / n, 6), "recall_at_5": round(hits5 / n, 6),
        "correct_at_1": int(hits1), "correct_at_5": int(hits5),
        "query_count": n, "gallery_photo_count": len(gallery),
        "gallery_identity_count": n,
        "inference_and_preparation_seconds": round(inference_seconds, 3),
        "protocol": protocol,
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    images_dir = ARTIFACTS / "dog_images"
    images_dir.mkdir(exist_ok=True)
    # All images necessary for sample queries and future uploaded-query search.
    for record in records:
        source = ROOT / record["path"]
        shutil.copyfile(source, images_dir / source.name)
    visible_queries = queries[:demo_samples]
    payload = {
        "model": {
            "name": "ResNet18 (ImageNet-1K V1)",
            "revision": "torchvision 0.20.1 / f37072fd",
            "status": "precomputed",
            "embedding_dimensions": 512,
            "pretrained_on": "ImageNet-1K",
            "dog_identity_training": False,
            "score_type": "cosine_similarity",
            "score_is_probability": False,
            "source": "https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.resnet18.html",
            "weights": WEIGHTS_URL,
        },
        "samples": [{key: item[key] for key in ["id", "image", "label", "identity"]} for item in visible_queries],
        "results": {item["id"]: all_results[item["id"]] for item in visible_queries},
        "stored_top_k": demo_top_k,
        "evaluation": evaluation,
        "sources": [
            {"name": "DogFaceNet aligned images and published identity splits", "url": DATASET_PAGE},
            {"name": "Original dataset code and paper", "url": DATASET_CODE},
            {"name": "Official record metadata and checksums", "url": RECORD_URL},
        ],
        "limitations": [
            "A general ImageNet feature encoder is used; this is not a dog-identity-trained or generative vision-language model.",
            "Cosine similarity is a ranking score, not the probability that two dogs are the same.",
            "The evaluation is closed-set and small: each query has a same-identity gallery example.",
            "Owners, shelter contacts, missing dates, and locations are not provided by this dataset.",
            "These outputs are candidate suggestions requiring human confirmation.",
        ],
    }
    (ARTIFACTS / "dogs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (ARTIFACTS / "dog_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (CACHE / "all_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, indent=2), flush=True)
    print(f"Export complete: {ARTIFACTS}", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=int, default=80)
    parser.add_argument("--photos-per-identity", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--demo-samples", type=int, default=12)
    parser.add_argument("--demo-top-k", type=int, default=20)
    args = parser.parse_args()
    prepare(args.identities, args.photos_per_identity, args.seed, args.demo_samples, args.demo_top_k)
