"""Service integration contracts. Mocked responses are never field-data evidence."""
import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from server import app

def photo():
    b=io.BytesIO();Image.new("RGB",(32,32),"white").save(b,format="PNG");return {"image":("input.png",b.getvalue(),"image/png")}

def test_missing_public_key_is_explicit(monkeypatch):
    for name in ["APMS_SERVICE_KEY","APMS_RESCUE_SERVICE_KEY","APMS_LOSS_SERVICE_KEY"]:monkeypatch.delenv(name,raising=False)
    with TestClient(app) as c:
        status=c.get("/api/public/status").json();assert not status["rescue_key_configured"]
        for kind in ["rescue","loss"]:
            r=c.post("/api/public/search",files=photo(),data={"kind":kind,"start_date":"2026-11-01","end_date":"2026-12-01"})
            assert r.status_code==503;assert "No authenticated" in r.json()["detail"]

def test_bad_filters_precede_any_download(monkeypatch):
    with TestClient(app) as c:
        r=c.post("/api/public/search",files=photo(),data={"kind":"unknown","start_date":"2026-11-01","end_date":"2026-12-01"})
        assert r.status_code==422
        assert c.get("/api/public/images/secret.env").status_code==404

def test_poster_route_redacts_by_default(monkeypatch):
    import dog_backend.poster
    def fake(image,**kwargs):
        assert kwargs=={"include_private":False}
        return {"text":"[private phone]","review_required":True,"fixture":"mock"}
    monkeypatch.setattr(dog_backend.poster,"analyze_poster",fake)
    with TestClient(app) as c:
        r=c.post("/api/poster/analyze",files=photo());assert r.status_code==200
        assert r.json()["review_required"] and r.json()["fixture"]=="mock"

def test_improved_encoder_real_sample():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    if not (root/"dog_backend/.cache/mobilenet_v3_large_comparison.npz").is_file():pytest.skip("Prepare official comparison weights and gallery.")
    manifest=json.loads((root/"dist/data/dogs.json").read_text())
    query=root/"dist"/manifest["samples"][0]["image"]
    with TestClient(app) as c:
        r=c.post("/api/dogs/search-improved",files={"image":("query.jpg",query.read_bytes(),"image/jpeg")})
        assert r.status_code==200
        assert r.json()["scores"][0]["identity"]==manifest["samples"][0]["identity"]
        assert r.json()["model"]["status"]=="live"
