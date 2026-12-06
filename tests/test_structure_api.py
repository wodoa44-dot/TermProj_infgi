"""Optional structure API: explicit contract mocks and real two-model inference."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from server import app

ROOT = Path(__file__).resolve().parents[1]


def test_missing_optional_assets_returns_explicit_setup_instructions(monkeypatch):
    """Mock only the missing-asset condition; no synthetic neural result."""
    from floorplan_backend import structure_service
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("Explicit optional-model contract test")
    monkeypatch.setattr(structure_service, "analyze_with_structure", missing)
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        result = client.post("/api/floorplan/analyze?include_structure=true",
                             files={"image": ("plan.png", image.read_bytes(), "image/png")})
    assert result.status_code == 503
    assert "prepare_structure_assets.py" in result.json()["detail"]


def test_actual_optional_analysis_returns_two_model_evidence_and_preserves_rejected_walls():
    from floorplan_backend.hawp_model import WEIGHTS_PATH
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    if not WEIGHTS_PATH.is_file() or not (ROOT / "floorplan_backend/weights/model_best_val_loss_var.pkl").is_file():
        pytest.skip("Prepare both official model checkpoints for real structure API inference")
    with TestClient(app) as client:
        result = client.post("/api/floorplan/analyze?include_structure=true",
                             files={"image": ("plan.png", image.read_bytes(), "image/png")})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["model"]["status"] == "live"
    assert len(body["model"]["structureModels"]) == 2
    assert body["structure"]["junctions"] and body["structure"]["lines"]
    assert body["structure"]["geometryPromoted"] is False
    assert body["model"]["structureGeometryPromoted"] is False
    assert "established" in body["geometrySource"].lower()
    assert "image" not in body and "pixelsPerMeter" not in body
    assert body["walls"] and body["doors"] and body["rooms"]
