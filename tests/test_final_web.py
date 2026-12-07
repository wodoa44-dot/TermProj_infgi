"""Final browser data and live API must select the same real ensemble walls."""
from geometry_compare import assert_frozen_wall_geometry
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from shapely.geometry import Polygon

from floorplan_backend.final_model import load_final_profile
from floorplan_backend.evaluate_centerline import source_hashes
from server import app

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def test_embedded_final_predictions_match_actual_frozen_outputs_and_keep_obstacles():
    data = read("dist/data/final_samples.json")
    original = read("dist/data/floorplans.json")
    frozen = read("dist/data/fragment_samples.json")
    profile, decision = load_final_profile()
    assert data["release"]["decoderSourceSha256"] == source_hashes()
    assert data["release"]["entryPointSha256"] == hashlib.sha256((ROOT / "floorplan_backend/final_model.py").read_bytes()).hexdigest()
    assert data["release"]["sampleRuntimeDownloads"] == 0
    assert data["release"]["browserNeuralInference"] is False
    assert data["model"]["finalModelId"] == profile["modelId"]
    assert decision["promotedMethod"] is None and decision["eligible"] is False
    assert len(data["samples"]) == 3
    for sample, reference, candidate in zip(data["samples"], original["samples"], frozen["samples"]):
        assert sample["id"] == reference["id"] == candidate["id"]
        assert sample["walls"] == candidate["graph_guarded"]["walls"]
        assert sample["referenceWallGeometry"]["walls"] == reference["walls"]
        assert sample["finalModelSelection"]["geometryMethod"] == "graph_guarded"
        assert sample["structure"]["selectedForFinalArtifact"] is True
        for key in ("rooms", "doors", "windows", "fixtures", "imageSize", "provenance"):
            assert sample[key] == reference[key]
        for feature in sample["walls"]:
            polygon = Polygon(feature["polygon"], feature.get("holes", []))
            assert polygon.is_valid and polygon.area > 0
        assert "evaluation" not in sample and "masks" not in sample
        assert "pixelsPerMeter" not in sample
    assert all(not run["neuralOutputCacheUsed"] for run in data["release"]["executions"])


def test_actual_final_profile_api_exposes_selected_walls_without_inventing_scale():
    profile, _ = load_final_profile()
    if any(not (ROOT / item["path"]).is_file() for item in profile["checkpoints"]):
        pytest.skip("Prepare both official checkpoints for actual final web inference")
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?model_profile=final",
                               files={"image": ("floorplan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    bundled = read("dist/data/final_samples.json")["samples"][0]
    assert_frozen_wall_geometry(result["walls"], bundled["walls"])
    assert_frozen_wall_geometry(result["referenceWallGeometry"]["walls"], bundled["referenceWallGeometry"]["walls"])
    assert result["finalModelSelection"] == bundled["finalModelSelection"]
    assert result["model"]["status"] == "live"
    assert result["model"]["originalDeploymentGatesPassed"] is False
    assert "image" not in result and "pixelsPerMeter" not in result


def test_final_api_missing_asset_contract_never_fabricates_geometry(monkeypatch):
    from floorplan_backend import final_model
    def missing(*args, **kwargs):
        raise FileNotFoundError("Explicit missing-model API contract mock")
    monkeypatch.setattr(final_model, "analyze_final", missing)
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?model_profile=final",
                               files={"image": ("floorplan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 503
    assert "prepare_structure_assets.py" in response.json()["detail"]
    assert "walls" not in response.json()


def test_unknown_final_profile_is_rejected():
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?model_profile=unverified",
                               files={"image": ("floorplan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 422
