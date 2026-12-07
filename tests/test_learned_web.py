"""Actual learned-model release and its explicit service contract."""
from pathlib import Path
import json
import hashlib
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon
from server import app

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text())


def test_learned_browser_artifact_uses_selected_weights_and_preserves_source_data():
    data=read("dist/data/learned_samples.json")
    reference=read("dist/data/floorplans.json")
    final_reference={s["id"]:s for s in read("dist/data/final_samples.json")["samples"]}
    artifact=read("assets/gate_pilot/manifest.json")["arms"]["joint"]
    assert data["model"]["newTrainingPerformed"] and data["model"]["frozenBackbones"]
    assert data["model"]["checkpoint"]==artifact
    assert data["release"]["sampleRuntimeDownloads"]==0
    assert data["release"]["browserNeuralInference"] is False
    assert data["release"]["automaticAccuracyPromotion"] is False
    for actual,source in zip(data["samples"],reference["samples"]):
        assert actual["learnedModelSelection"]["offsetSha256"]==artifact["sha256"]
        assert actual["learnedModelSelection"]["selectedEpoch"]==8
        for key in ("rooms","doors","windows","fixtures","imageSize","provenance"):
            assert actual[key]==source[key]
        assert [w for w in actual["walls"] if w["classId"]!=2]==[w for w in final_reference[actual["id"]]["walls"] if w["classId"]!=2]
        assert all(Polygon(w["polygon"],w.get("holes",[])).is_valid for w in actual["walls"])
        assert not any(k in actual for k in ("pixelsPerMeter","evaluation","masks"))


def test_original_demo_regressions_are_retained_without_post_test_checkpoint_selection():
    rows=read("docs/learned_web_release.json")["executions"]
    assert len(rows)==3
    assert all(r["metrics"]["learned_joint"]["wallIoU"]<r["metrics"]["pretrained"]["wallIoU"] for r in rows)
    assert all(r["metrics"]["learned_joint"]["doorAndWindowMasksUnchanged"] for r in rows)
    assert all(r["metrics"]["learned_joint"]["newWallPixelsInsidePredictedOpenings"]==0 for r in rows)


def test_both_standalone_routes_return_committed_html():
    with TestClient(app) as client:
        for name in ("RoomPlanner.html","RoomPlannerLearned.html"):
            response=client.get("/"+name)
            assert response.status_code==200 and response.content==(ROOT/name).read_bytes()


def test_actual_learned_api_runs_the_selected_joint_weights(monkeypatch):
    import torch
    assets=ROOT/"floorplan_backend/weights"
    if not all((assets/name).is_file() for name in ("model_best_val_loss_var.pkl","hawpv3-imagenet-03a84.pth")):
        pytest.skip("Prepare the two official base checkpoints; no mocked prediction")
    monkeypatch.setenv("ROOM_PLANNER_DEVICE","cuda" if torch.cuda.is_available() else "cpu")
    path=ROOT/"dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        health=client.get("/api/health").json()
        assert health["floorplan"]["learned"]["status"]=="ready"
        response=client.post("/api/floorplan/analyze?model_profile=learned_joint",
            files={"image":("floorplan.png",path.read_bytes(),"image/png")})
    assert response.status_code==200,response.text
    result=response.json()
    expected=read("dist/data/learned_samples.json")["samples"][0]
    # The trained task is Wall class 2. Other contours are frozen to the
    # same live query reference; native CPU/GPU contours need not be identical.
    assert [w for w in result["walls"] if w["classId"]==2]==[w for w in expected["walls"] if w["classId"]==2]
    assert [w for w in result["walls"] if w["classId"]!=2]==[w for w in result["referenceWallGeometry"]["walls"] if w["classId"]!=2]
    assert result["learnedModelSelection"]["offsetSha256"]==expected["learnedModelSelection"]["offsetSha256"]
    assert result["model"]["newTrainingPerformed"] is True
    assert result["model"]["status"]=="live"
    assert result["model"]["sparseHawpVerifierFineTuned"] is False
    assert "image" not in result and "pixelsPerMeter" not in result


def test_learned_missing_asset_contract_returns_setup_error(monkeypatch):
    from floorplan_backend.gate_learning import service
    def missing(*args,**kwargs):
        raise FileNotFoundError("Explicit missing-asset contract mock, no fake geometry")
    monkeypatch.setattr(service,"analyze_learned",missing)
    path=ROOT/"dist/data/floorplan/cubicasa_01.png"
    with TestClient(app) as client:
        response=client.post("/api/floorplan/analyze?model_profile=learned_joint",
            files={"image":("floorplan.png",path.read_bytes(),"image/png")})
    assert response.status_code==503
    assert "prepare_structure_assets.py" in response.json()["detail"]
    assert "walls" not in response.json()
