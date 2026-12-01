"""Exercise the public upload contract and real-model integration when prepared.

No checkpoint is downloaded by the tests. Live tests skip explicitly if the
official assets have not been prepared with scripts/prepare_all.py.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server import app, MAX_UPLOAD_BYTES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as session:
        yield session


def small_png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), (120, 70, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("payload,expected", [(b"", 400), (b"not an image", 400),
                                              (b"x" * (MAX_UPLOAD_BYTES + 1), 413)])
def test_invalid_upload_has_actionable_error(client, payload, expected):
    response = client.post("/api/dogs/search", files={"image": ("query.png", payload, "image/png")})
    assert response.status_code == expected
    assert response.json()["detail"]
    assert "scores" not in response.json()


@pytest.mark.parametrize("top_k", [0, 51])
def test_candidate_limit_is_validated(client, top_k):
    response = client.post("/api/dogs/search", data={"top_k": top_k},
                           files={"image": ("query.png", small_png(), "image/png")})
    assert response.status_code == 422


def test_missing_assets_returns_setup_command(client, monkeypatch):
    import dog_backend.retrieval

    def missing_assets(*_args, **_kwargs):
        raise FileNotFoundError("Assets intentionally unavailable for this test")

    monkeypatch.setattr(dog_backend.retrieval, "infer", missing_assets)
    response = client.post("/api/dogs/search", files={"image": ("query.png", small_png(), "image/png")})
    assert response.status_code == 503
    assert "scripts/prepare_all.py --only dog" in response.json()["detail"]
    assert "scores" not in response.json()


def test_live_query_matches_measured_sample(client):
    manifest_path = ROOT / "dist/data/dogs.json"
    if not manifest_path.exists() or client.get("/api/health").json()["dog"]["status"] != "ready":
        pytest.skip("Prepare official dog assets to run live inference.")
    manifest = json.loads(manifest_path.read_text())
    query = manifest["samples"][0]
    image_path = ROOT / "dist" / query["image"].lstrip("/")
    response = client.post("/api/dogs/search", data={"top_k": 20},
                           files={"image": ("renamed-query.jpg", image_path.read_bytes(), "image/jpeg")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model"]["status"] == "live"
    assert result["scores"] == manifest["results"][query["id"]][:20]
    assert len({match["identity"] for match in result["scores"]}) == 20


def test_exact_gallery_image_is_excluded_after_renaming(client):
    records_path = ROOT / "dog_backend/.cache/gallery.json"
    if not records_path.exists() or client.get("/api/health").json()["dog"]["status"] != "ready":
        pytest.skip("Prepare official dog assets to test pixel self-match exclusion.")
    reference = json.loads(records_path.read_text())[0]
    payload = (ROOT / "dog_backend" / reference["path"]).read_bytes()
    response = client.post("/api/dogs/search", data={"top_k": 20},
                           files={"image": ("different-filename.jpg", payload, "image/jpeg")})
    assert response.status_code == 200, response.text
    assert reference["id"] not in {match["id"] for match in response.json()["scores"]}


def test_live_floorplan_exports_bounded_geometry_without_guessed_scale(client):
    image_path = ROOT / "dist/data/floorplan/cubicasa_01.png"
    if not image_path.exists() or client.get("/api/health").json()["floorplan"]["status"] != "ready":
        pytest.skip("Prepare official CubiCasa assets to run live floorplan inference.")
    with Image.open(image_path) as image:
        width, height = image.size
    response = client.post("/api/floorplan/analyze",
                           files={"image": ("floorplan.png", image_path.read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model"]["status"] == "live"
    assert result["imageSize"] == {"width": width, "height": height}
    assert result["rooms"] and result["walls"] and result["doors"]
    assert "metersPerPixel" not in result
    assert any(region.get("holes") for region in result["walls"])
    for collection in ["rooms", "walls", "doors", "windows", "fixtures"]:
        for region in result[collection]:
            for ring in [region["polygon"], *region.get("holes", [])]:
                assert all(0 <= x < width and 0 <= y < height for x, y in ring)


def test_exported_images_and_masks_are_available(client):
    dog_path, floor_path = ROOT / "dist/data/dogs.json", ROOT / "dist/data/floorplans.json"
    if not dog_path.exists() or not floor_path.exists():
        pytest.skip("Prepare both exported demonstration manifests first.")
    dogs, floorplans = json.loads(dog_path.read_text()), json.loads(floor_path.read_text())
    paths = {item["image"] for item in dogs["samples"]}
    paths.update(match["image"] for results in dogs["results"].values() for match in results)
    for sample in floorplans["samples"]:
        paths.add(sample["image"])
        paths.update(sample["masks"].values())
    assert all((ROOT / "dist" / path.lstrip("/")).is_file() for path in paths)
    assert client.get("/").status_code == 200
