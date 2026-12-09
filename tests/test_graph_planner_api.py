"""HTTP contract checks explicitly stub model inference; runtime proof is separate."""
import io
from pathlib import Path
import pytest
from PIL import Image
from fastapi.testclient import TestClient
import graph_server
import server
from floorplan_backend.graph_planner_integration import service

client=TestClient(graph_server.app)


def image_bytes():
    out=io.BytesIO();Image.new("RGB",(32,24),"white").save(out,format="PNG");return out.getvalue()


def test_health_identifies_graph_profile_without_downloading():
    r=client.get("/api/graph-health")
    assert r.status_code==200 and r.json()["modelId"]=="room-planner-refined-graph-v1"
    assert not r.json()["downloadsDuringInference"]


def test_invalid_and_missing_images_are_rejected():
    assert client.post("/api/floorplan/graph/analyze").status_code==422
    assert client.post("/api/floorplan/graph/analyze",files={"image":("bad.png",b"not an image","image/png")}).status_code==400


def test_upload_limit_is_enforced_before_inference(monkeypatch):
    monkeypatch.setattr(server,"MAX_UPLOAD_BYTES",32)
    r=client.post("/api/floorplan/graph/analyze",files={"image":("image.png",image_bytes(),"image/png")})
    assert r.status_code==413


def test_mock_success_uses_and_deletes_only_private_upload_directory(monkeypatch):
    seen=[]
    def fake(path,device):
        seen.append(Path(path));assert Path(path).is_relative_to(graph_server.WORK/"private/graph_planner_uploads")
        assert Path(path).exists()
        return {"sample":{"id":"mock-only","imageSize":{"width":32,"height":24},"rooms":[],"walls":[],"doors":[],
            "wallGraph":{"nodes":[],"edges":[]},"image":"private-should-not-be-returned"},
            "model":{"modelId":"explicit-contract-test-stub","status":"mock"}}
    monkeypatch.setattr(service,"analyze_graph",fake)
    r=client.post("/api/floorplan/graph/analyze",files={"image":("image.png",image_bytes(),"image/png")})
    assert r.status_code==200 and r.json()["model"]["status"]=="mock"
    assert "image" not in r.json() and seen and not seen[0].exists() and not seen[0].parent.exists()


@pytest.mark.parametrize("error,status",[(FileNotFoundError("mock missing asset"),503),(ValueError("mock inference failure"),500)])
def test_mock_model_errors_are_reported_and_temporary_files_removed(monkeypatch,error,status):
    seen=[]
    def fake(path,device):seen.append(Path(path));raise error
    monkeypatch.setattr(service,"analyze_graph",fake)
    r=client.post("/api/floorplan/graph/analyze",files={"image":("image.png",image_bytes(),"image/png")})
    assert r.status_code==status and seen and not seen[0].exists() and not seen[0].parent.exists()
