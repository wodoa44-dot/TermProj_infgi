"""Native adaptation artifacts, preserved history and real service integration."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from server import app

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def test_selected_checkpoint_is_bound_before_fresh_test_and_matches_training():
    selection = read("docs/adaptation_v2/selection.json")
    results = read("docs/adaptation_v2/results.json")
    assert selection["selectedBeforeFreshTestInference"] and not selection["testUsedForSelection"]
    assert not selection["demosUsedForSelection"]
    assert datetime.fromisoformat(selection["frozenAtUtc"]) < datetime.fromisoformat(results["generatedAtUtc"])
    assert results["selectionSha256"] == digest("docs/adaptation_v2/selection.json")
    assert results["artifactManifestSha256"] == digest("assets/adaptation_v2/manifest.json")
    for arm in ("data_aligned", "anchored"):
        report = read("docs/adaptation_v2/" + arm + "_training.json")
        assert report["testImagesLoaded"] is False and report["testLabelsUsed"] is False
        assert len(report["trainingIds"]) == 64 and len(report["validationIds"]) == 16
        assert len(report["epochs"]) == 20
        assert report["selectedCheckpointSha256"] == selection["arms"][arm]["sha256"]
        for name, expected in report["sources"].items():
            assert digest(name) == expected


def test_portable_artifacts_contain_only_declared_trainable_modules():
    manifest = read("assets/adaptation_v2/manifest.json")
    assert manifest["selectedArm"] == "anchored"
    for arm, record in manifest["arms"].items():
        assert digest(record["path"]) == record["sha256"]
        with np.load(ROOT / record["path"], allow_pickle=False) as tensors:
            assert all(k.startswith(("replace::fusion.", "offset::native.")) for k in tensors.files)
            assert all(tensors[k].dtype == np.float32 for k in tensors.files)
            assert all(np.isfinite(tensors[k]).all() for k in tensors.files)
            offsets = [k for k in tensors.files if k.startswith("offset::")]
            assert bool(offsets) == (record["selectedStage"] == "joint")
    report = read("docs/adaptation_v2/anchored_training.json")
    assert all(value > 0 for value in report["selectedParameterAbsoluteDelta"].values())
    old = read("docs/adaptation_v2/v1_reference.json")
    for record in old["weightArtifacts"].values():
        assert digest(record["path"]) == record["sha256"]


def test_all_23_cases_keep_protected_openings_and_report_regressions():
    results = read("docs/adaptation_v2/results.json")
    assert len(results["groups"]["diagnostic3"]["rows"]) == 3
    assert len(results["groups"]["freshTest20"]["rows"]) == 20
    for group in results["groups"].values():
        for row in group["rows"]:
            assert set(row["arms"]) == {"pretrained", "v1_joint", "data_aligned", "anchored"}
            for record in row["arms"].values():
                metrics = record["metrics"]
                assert metrics["doorAndWindowMasksUnchanged"]
                assert metrics["newWallPixelsInsidePredictedOpenings"] == 0
    demos = results["groups"]["diagnostic3"]["rows"]
    # Preserve both the actual repair and the remaining reference trade-off.
    assert all(r["arms"]["v1_joint"]["metrics"]["wallIoU"] < r["arms"]["anchored"]["metrics"]["wallIoU"]
               < r["arms"]["pretrained"]["metrics"]["wallIoU"] for r in demos)
    paired = results["groups"]["freshTest20"]["pairedWallIoU"]["anchored_vs_pretrained"]
    assert paired["wins"] == 13 and paired["losses"] == 7
    assert paired["pairedBootstrap95Percentile"][0] < 0 < paired["pairedBootstrap95Percentile"][1]


def test_native_browser_geometry_preserves_all_nonwall_sources():
    adapted = read("dist/data/adapted_samples.json")
    original = read("dist/data/floorplans.json")
    reference = {s["id"]: s for s in read("dist/data/final_samples.json")["samples"]}
    for actual, source in zip(adapted["samples"], original["samples"]):
        for key in ("rooms", "doors", "windows", "fixtures", "imageSize", "provenance"):
            assert actual[key] == source[key]
        assert [w for w in actual["walls"] if w["classId"] != 2] == [
            w for w in reference[source["id"]]["walls"] if w["classId"] != 2]
        assert actual["learnedModelSelection"]["modelId"] == "room-planner-native-adaptation-v2"
        assert actual["learnedModelSelection"]["stage"] == "joint"
        assert "pixelsPerMeter" not in actual
    assert adapted["release"]["browserNeuralInference"] is False
    assert adapted["release"]["sampleRuntimeDownloads"] == 0


def test_new_standalone_routes_serve_embedded_assets_without_model_downloads():
    with TestClient(app) as client:
        for name in ("RoomPlannerAdapted.html", "RoomPlannerAdaptation.html"):
            response = client.get("/" + name)
            assert response.status_code == 200
            assert response.content == (ROOT / name).read_bytes()
            assert not re.search(r'<script[^>]+src=', response.text)
            assert not re.search(r'<link[^>]+stylesheet', response.text)
            assert "data:image/png;base64," in response.text


def test_actual_native_api_matches_the_committed_portable_prediction(monkeypatch):
    torch = pytest.importorskip("torch")
    if not all((ROOT / "floorplan_backend/weights" / name).exists() for name in
               ("model_best_val_loss_var.pkl", "hawpv3-imagenet-03a84.pth")):
        pytest.skip("Optional actual neural integration: prepare official base checkpoints")
    monkeypatch.setenv("ROOM_PLANNER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["floorplan"]["adapted"]["status"] == "ready"
        response = client.post("/api/floorplan/analyze?model_profile=adapted",
            files={"image": ("floorplan.png", (ROOT / "dist/data/floorplan/cubicasa_01.png").read_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    actual = response.json()
    expected = read("dist/data/adapted_samples.json")["samples"][0]
    assert [w for w in actual["walls"] if w["classId"] == 2] == [w for w in expected["walls"] if w["classId"] == 2]
    assert [w for w in actual["walls"] if w["classId"] != 2] == [
        w for w in actual["referenceWallGeometry"]["walls"] if w["classId"] != 2]
    assert actual["learnedModelSelection"]["offsetSha256"] == expected["learnedModelSelection"]["offsetSha256"]
    assert actual["model"]["selectedArm"] == "anchored" and actual["model"]["newTrainingPerformed"]
    assert actual["model"]["status"] == "live" and not actual["model"]["sparseHawpVerifierFineTuned"]
    assert "image" not in actual and "pixelsPerMeter" not in actual


def test_missing_native_asset_contract_never_returns_fake_geometry(monkeypatch):
    from floorplan_backend.adaptation_v2 import service
    def missing(*args, **kwargs):
        raise FileNotFoundError("Explicit missing-asset contract mock; no fake geometry")
    monkeypatch.setattr(service, "analyze_adapted", missing)
    with TestClient(app) as client:
        response = client.post("/api/floorplan/analyze?model_profile=adapted",
            files={"image": ("scan.png", (ROOT / "dist/data/floorplan/cubicasa_01.png").read_bytes(), "image/png")})
    assert response.status_code == 503
    assert "walls" not in response.json()
