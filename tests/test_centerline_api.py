"""Actual pretrained version-3 inference and explicit missing-asset contracts."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from server import app

ROOT = Path(__file__).resolve().parents[1]


def test_actual_version_three_inference_exposes_reviewed_fragments_and_retains_baseline():
    from floorplan_backend.hawp_model import WEIGHTS_PATH
    from floorplan_backend.structure_evidence import cached_evidence
    from floorplan_backend.fragment_service import fragment_policy
    if not WEIGHTS_PATH.is_file() or not (ROOT / "floorplan_backend/weights/model_best_val_loss_var.pkl").is_file():
        pytest.skip("Prepare both official checkpoints for actual new-image inference")
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?include_structure=true&structure_version=3",
                               files={"image": ("floorplan.png", image.read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    _, decision = fragment_policy()
    assert result["model"]["status"] == "live"
    assert result["model"]["structureVersion"] == 3
    assert result["model"]["fragmentJointProgress"] == decision["jointProgress"]
    assert result["model"]["structureGeometryPromoted"] is False
    assert set(result["structureComparisons"]) == {"graph_guarded", "keep_all", "junction_v2", "ensemble_v2", "hawp_raw", "hawp_only"}
    graph = result["structureComparisons"]["graph_guarded"]["structure"]
    assert graph["localGraphGuardEnabled"] is True
    assert graph["fragmentCounts"]["reviewed"] == len(graph["fragmentReviews"])
    reference = cached_evidence(image, ROOT / ".cache/structure-evidence")
    assert result["walls"] == reference["baselinePlan"]["walls"]
    assert result["doors"] == reference["baselinePlan"]["doors"]
    assert "image" not in result and "pixelsPerMeter" not in result


def test_version_three_missing_asset_mock_does_not_fabricate_predictions(monkeypatch):
    from floorplan_backend import fragment_service
    def missing(*args, **kwargs):
        raise FileNotFoundError("Explicit missing-model contract mock")
    monkeypatch.setattr(fragment_service, "analyze_with_fragments", missing)
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        result = client.post("/api/floorplan/analyze?include_structure=true&structure_version=3",
                             files={"image": ("floorplan.png", image.read_bytes(), "image/png")})
    assert result.status_code == 503
    assert "prepare_structure_assets.py" in result.json()["detail"]
