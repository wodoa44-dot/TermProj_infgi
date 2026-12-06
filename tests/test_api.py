"""Room Planner upload contracts and real checkpoint integration.

No model downloads occur in tests. Live inference skips explicitly when the
official checkpoint or original sample is absent; no fake prediction is used.
"""
from __future__ import annotations
import io
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from server import app,MAX_UPLOAD_BYTES

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as session:yield session

def png(size=(20,20)):
    buffer=io.BytesIO();Image.new("RGB",size,"white").save(buffer,format="PNG");return buffer.getvalue()

@pytest.mark.parametrize("payload,expected",[(b"",400),(b"not an image",400),(b"x"*(MAX_UPLOAD_BYTES+1),413),(png((8,8)),400)])
def test_invalid_upload_has_actionable_error(client,payload,expected):
    response=client.post("/api/floorplan/analyze",files={"image":("input.png",payload,"image/png")})
    assert response.status_code==expected
    assert response.json()["detail"]
    assert "rooms" not in response.json()

def test_health_and_api_are_room_planner_only(client):
    response=client.get("/api/health")
    assert response.status_code==200
    assert set(response.json())=={"status","application","mode","floorplan","uploads"}
    assert response.json()["application"]=="Room Planner"
    assert set(app.openapi()["paths"])=={"/api/health","/api/floorplan/analyze","/standalone.html"}

def test_missing_model_returns_setup_instruction(client,monkeypatch):
    import floorplan_backend.inference
    def missing(*args,**kwargs):raise FileNotFoundError("Model intentionally absent for contract test")
    monkeypatch.setattr(floorplan_backend.inference,"load_model",missing)
    response=client.post("/api/floorplan/analyze",files={"image":("input.png",png(),"image/png")})
    assert response.status_code==503
    assert "python scripts/prepare_inference.py" in response.json()["detail"]

def test_live_floorplan_outputs_original_coordinates_without_guessed_scale(client):
    path=ROOT/"dist/data/floorplan/cubicasa_01.png"
    if not path.is_file() or client.get("/api/health").json()["floorplan"]["status"]!="ready":pytest.skip("Prepare official CubiCasa assets for live inference.")
    with Image.open(path) as source:width,height=source.size
    response=client.post("/api/floorplan/analyze",files={"image":("floorplan.png",path.read_bytes(),"image/png")})
    assert response.status_code==200,response.text
    result=response.json()
    assert result["model"]["status"]=="live"
    assert result["model"]["recognitionMethod"]
    from floorplan_backend.recognition_service import validated_profile
    from os import environ
    profile,_=validated_profile()
    refined=profile is not None and environ.get("FIELDWORK_RECOGNITION_MODE","").lower()!="baseline"
    if refined:
        assert result["model"]["recognitionProfile"]==profile["profile"]
        assert "four-view" in result["geometrySource"].lower()
        assert result["geometryCleanup"]["counts"]["invalidAfter"]==0
    assert result["imageSize"]=={"width":width,"height":height}
    assert result["rooms"] and result["walls"] and result["doors"]
    assert "pixelsPerMeter" not in result
    assert any(wall.get("holes") for wall in result["walls"])
    for key in ["rooms","walls","doors","windows","fixtures"]:
        for feature in result[key]:
            for ring in [feature["polygon"],*feature.get("holes",[])]:assert all(0<=x<width and 0<=y<height for x,y in ring)
            if refined:
                from shapely.geometry import Polygon
                shape=Polygon(feature["polygon"],feature.get("holes",[]))
                assert shape.is_valid and shape.area>0

def test_real_sample_images_and_masks_are_shipped(client):
    manifest=json.loads((ROOT/"dist/data/floorplans.json").read_text(encoding="utf-8"))
    assert len(manifest["samples"])==3
    for sample in manifest["samples"]:
        for path in [sample["image"],*sample["masks"].values()]:assert (ROOT/"dist"/path.lstrip("/")).is_file()
    response=client.get("/");assert response.status_code==200
    assert response.text.count('id="floor-app"')==1
    assert "<title>Room Planner</title>" in response.text

def test_standalone_has_local_dependencies_and_one_workspace(client):
    response=client.get("/standalone.html")
    assert response.status_code==200
    assert response.text.count('id="floor-app"')==1
    assert '<script defer src=' not in response.text
    assert '<link rel="stylesheet"' not in response.text
    assert "data:image/png;base64," in response.text
