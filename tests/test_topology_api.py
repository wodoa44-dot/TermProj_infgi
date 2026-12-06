"""Actual HAWP-only and two-model API execution; contract mocks stay explicit."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from server import app

ROOT = Path(__file__).resolve().parents[1]


def test_actual_hawp_only_succeeds_when_cubicasa_entry_points_are_forbidden(monkeypatch):
    from floorplan_backend import inference, structure_evidence
    from floorplan_backend.hawp_model import WEIGHTS_PATH
    from floorplan_backend.hawp_only import analyze_hawp_only
    if not WEIGHTS_PATH.is_file():
        pytest.skip("Prepare the official HAWP checkpoint for actual inference")
    def forbidden(*args, **kwargs):
        raise AssertionError("Independent HAWP must not call CubiCasa")
    monkeypatch.setattr(inference, "load_model", forbidden)
    monkeypatch.setattr(structure_evidence, "acquire_evidence", forbidden)
    result = analyze_hawp_only(ROOT / "dist/data/floorplan/cubicasa_01.png")
    assert result["model"]["parameterCount"] == 11730496
    assert result["model"]["inputShape"] == [1, 1, 512, 512]
    assert len(result["originalImageLines"]) == 515
    assert not result["graph"]["openingPoints"]
    assert all(point["score"] is None for point in result["graph"]["junctions"])


def test_actual_version_two_api_returns_controls_and_keeps_established_walls():
    from floorplan_backend.hawp_model import WEIGHTS_PATH
    if not WEIGHTS_PATH.is_file() or not (ROOT / "floorplan_backend/weights/model_best_val_loss_var.pkl").is_file():
        pytest.skip("Prepare both official checkpoints for actual API inference")
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?include_structure=true&structure_version=2",
                               files={"image": ("plan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model"]["status"] == "live"
    assert result["model"]["structureVersion"] == 2
    assert result["model"]["structureGeometryPromoted"] is False
    assert set(result["structureComparisons"]) == {"junction_v2", "ensemble_v2", "hawp_raw", "hawp_only"}
    assert result["structureComparisons"]["hawp_raw"]["structure"]["openingPoints"] == []
    assert result["walls"] and result["doors"] and result["rooms"]
    assert "established" in result["geometrySource"].lower()
    assert "pixelsPerMeter" not in result and "image" not in result


def test_version_two_missing_assets_contract_is_explicitly_mocked(monkeypatch):
    from floorplan_backend import topology_service
    def missing(*args, **kwargs):
        raise FileNotFoundError("Explicit missing-asset mock; no model output")
    monkeypatch.setattr(topology_service, "analyze_with_topology", missing)
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?include_structure=true&structure_version=2",
                               files={"image": ("plan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 503
    assert "prepare_structure_assets.py" in response.json()["detail"]


def test_unknown_structure_version_is_rejected_before_any_inference():
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?include_structure=true&structure_version=3",
                               files={"image": ("plan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 422
