"""Dog-only nearest-neighbour retrieval with exact-source self matches removed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .encoder import DEFAULT_WEIGHTS, ResNet18Encoder, open_rgb, pixel_hash

ROOT = Path(__file__).resolve().parent
DEFAULT_INDEX = ROOT / ".cache" / "gallery.npz"
DEFAULT_RECORDS = ROOT / ".cache" / "gallery.json"


def rank_unique_identities(query: np.ndarray, embeddings: np.ndarray, records: list[dict],
                           top_k: int = 5, exclude_pixel_hash: str | None = None,
                           exclude_id: str | None = None) -> list[dict]:
    if not 1 <= int(top_k) <= 50:
        raise ValueError("top_k must be between 1 and 50")
    scores = embeddings @ np.asarray(query, dtype=np.float32)
    ranked = np.argsort(-scores, kind="stable")
    matches, seen_identities = [], set()
    for index in ranked:
        record = records[int(index)]
        if exclude_id and record["id"] == exclude_id:
            continue
        if exclude_pixel_hash and record["pixel_hash"] == exclude_pixel_hash:
            continue
        identity = record["identity"]
        if identity in seen_identities:
            continue
        seen_identities.add(identity)
        matches.append({
            "id": record["id"], "image": record["image"],
            "similarity": round(float(scores[index]), 6), "identity": identity,
            "label": f"DogFaceNet identity {identity}",
        })
        if len(matches) == top_k:
            break
    return matches


class DogRetriever:
    def __init__(self, index_path: str | Path = DEFAULT_INDEX,
                 records_path: str | Path = DEFAULT_RECORDS,
                 weights_path: str | Path = DEFAULT_WEIGHTS):
        self.index_path = Path(index_path)
        self.records_path = Path(records_path)
        self.weights_path = Path(weights_path)
        self._encoder = None
        self._embeddings = None
        self._records = None

    def status(self) -> dict:
        ready = all(p.is_file() for p in [self.index_path, self.records_path, self.weights_path])
        return {
            "status": "ready" if ready else "not_prepared",
            "model": ResNet18Encoder.name,
            "pretrained_on": "ImageNet-1K",
            "dog_identity_training": False,
            "score": "cosine_similarity_not_probability",
            "scope": "Dogs only; candidate retrieval requires human confirmation",
        }

    def infer(self, image_path: str | Path, top_k: int = 5) -> list[dict]:
        if self.status()["status"] != "ready":
            raise FileNotFoundError("Dog retrieval index is not prepared. Run python -m dog_backend.prepare.")
        if self._encoder is None:
            self._encoder = ResNet18Encoder(self.weights_path)
            with np.load(self.index_path, allow_pickle=False) as archive:
                self._embeddings = archive["embeddings"]
            self._records = json.loads(self.records_path.read_text(encoding="utf-8"))
        image = open_rgb(image_path)
        vector = self._encoder.encode([image])[0]
        return rank_unique_identities(vector, self._embeddings, self._records, top_k,
                                      exclude_pixel_hash=pixel_hash(image))


_service: DogRetriever | None = None


def infer(image_path: str | Path, top_k: int = 5) -> list[dict]:
    """Public API consumed by the shared FastAPI server."""
    global _service
    if _service is None:
        _service = DogRetriever()
    return _service.infer(image_path, top_k)
