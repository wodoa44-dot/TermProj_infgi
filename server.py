"""Serve both EF2039 applications and run their pretrained models on local CPU.

Static hosting can display the measured sample results without this process.
New uploads require this server; no substitute predictions are generated.
"""

from __future__ import annotations

import asyncio
import io
import logging
import tempfile
import time
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
logger = logging.getLogger("model_apps")
app = FastAPI(title="Find My Dog and Room Planner", version="0.1.0")
allowed_origins=[x.strip() for x in os.environ.get("FIELDWORK_ALLOWED_ORIGINS", "").split(",") if x.strip()]
if allowed_origins:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware,allow_origins=allowed_origins,allow_methods=["GET","POST"],allow_headers=["Content-Type"],allow_credentials=False)
inference_lock = asyncio.Lock()


@app.get("/standalone.html")
def standalone_html():
    path=ROOT/"Fieldwork.html"
    if not path.exists():raise HTTPException(404,"Build the standalone HTML first.")
    return FileResponse(path,media_type="text/html")


@app.post("/api/poster/analyze")
async def analyze_poster_image(image: Annotated[UploadFile, File()]):
    normalized=await decode_upload(image)
    from dog_backend.poster import analyze_poster
    try:
        async with inference_lock:
            return await run_in_threadpool(analyze_poster,normalized,include_private=False)
    except FileNotFoundError as exc:raise HTTPException(503,str(exc)) from None
    except (RuntimeError,ValueError):raise HTTPException(500,"Poster analysis failed. Check optional OCR weights and image quality.") from None


@app.get("/api/public/status")
def public_status():
    from dog_backend.public_api import PublicAnimalClient
    return PublicAnimalClient().status()


@app.post("/api/dogs/search-improved")
async def search_dogs_improved(image: Annotated[UploadFile,File()],top_k: Annotated[int,Form(ge=1,le=50)]=5):
    normalized=await decode_upload(image)
    def infer_improved():
        import json
        import numpy as np
        from dog_backend.enhancement import MobileNetV3Encoder
        from dog_backend.encoder import pixel_hash
        from dog_backend.retrieval import rank_unique_identities
        index=ROOT/"dog_backend/.cache/mobilenet_v3_large_comparison.npz"
        records=json.loads((ROOT/"dog_backend/.cache/gallery.json").read_text(encoding="utf-8"))
        with np.load(index,allow_pickle=False) as archive:features=archive["embeddings"][:len(records)]
        vector=MobileNetV3Encoder().encode([normalized])[0]
        return {"model":{"name":MobileNetV3Encoder.name,"status":"live","score_is_probability":False},"scores":rank_unique_identities(vector,features,records,top_k,exclude_pixel_hash=pixel_hash(normalized))}
    try:
        async with inference_lock:return await run_in_threadpool(infer_improved)
    except FileNotFoundError:raise HTTPException(503,"Prepare the optional comparison with python -m dog_backend.compare --download.") from None


@app.get("/api/public/images/{filename}")
def official_cached_image(filename: str):
    import re
    from dog_backend.public_api import DEFAULT_CACHE
    if not re.fullmatch(r"[a-f0-9]{64}\.jpg", filename):
        raise HTTPException(404, "Image not found.")
    path=DEFAULT_CACHE/"images"/filename
    if not path.is_file():
        raise HTTPException(404, "Image expired; repeat the official search.")
    return FileResponse(path,media_type="image/jpeg",headers={"Cache-Control":"private, max-age=3600"})


@app.post("/api/public/search")
async def public_search(image: Annotated[UploadFile, File()], kind: Annotated[str,Form()]="rescue",
                        start_date: Annotated[str,Form()]="", end_date: Annotated[str,Form()]="",
                        region: Annotated[str,Form()]="", district: Annotated[str,Form()]="",
                        breed: Annotated[str,Form()]="", top_k: Annotated[int,Form(ge=1,le=50)]=10,
                        min_similarity: Annotated[float,Form(ge=0,le=1)]=.6,
                        use_detection: Annotated[bool,Form()]=True):
    normalized=await decode_upload(image)
    from dog_backend.public_api import PublicAPIError, MissingAPIKey
    from dog_backend.public_search import search_public
    try:
        async with inference_lock:
            return await run_in_threadpool(search_public,normalized,kind,start_date,end_date,region=region,district=district,breed=breed,top_k=top_k,min_similarity=min_similarity,use_detection=use_detection)
    except MissingAPIKey as exc:raise HTTPException(503,str(exc)) from None
    except PublicAPIError as exc:raise HTTPException(502,str(exc)) from None
    except FileNotFoundError as exc:raise HTTPException(503,str(exc)) from None
    except ValueError as exc:raise HTTPException(422,str(exc)) from None


async def decode_upload(upload: UploadFile) -> Image.Image:
    """Validate actual image bytes and normalize orientation before inference."""
    payload = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(400, "Choose an image file before running analysis.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image must be smaller than 12 MiB.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "The image must contain no more than 30 million pixels.")
            if image.width < 16 or image.height < 16:
                raise HTTPException(400, "The image must be at least 16 pixels on each side.")
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            normalized.load()
            return normalized
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "This file is not a supported JPG, PNG or WebP image.") from exc


@app.get("/api/health")
def health() -> dict:
    """Expose readiness without loading either large model into memory."""
    from dog_backend.retrieval import DogRetriever

    floor_weights = list((ROOT / "floorplan_backend").rglob("model_best_val_loss_var.pkl"))
    return {
        "status": "ok",
        "mode": "local_inference",
        "dog": DogRetriever().status(),
        "floorplan": {
            "status": "ready" if floor_weights else "not_prepared",
            "model": "CubiCasa5K / hg_furukawa_original",
        },
        "uploads": "Processed temporarily and deleted after inference.",
    }


@app.post("/api/dogs/search")
async def search_dogs(
    image: Annotated[UploadFile, File()],
    top_k: Annotated[int, Form(ge=1, le=50)] = 5,
) -> dict:
    """Rank distinct dog identities; similarity is not an identity probability."""
    normalized = await decode_upload(image)
    from dog_backend.encoder import ResNet18Encoder
    from dog_backend.retrieval import infer

    started = time.perf_counter()
    try:
        # Serialize CPU inference to avoid competing model loads in a small machine.
        async with inference_lock:
            with tempfile.TemporaryDirectory(prefix="dog_query_") as temporary:
                query_path = Path(temporary) / "query.png"
                normalized.save(query_path)
                scores = await run_in_threadpool(infer, query_path, top_k)
        return {
            "model": {"name": ResNet18Encoder.name, "status": "live", "revision": ResNet18Encoder.revision},
            "scores": scores,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "self_matches": "Pixel-identical images are excluded.",
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, "Dog model or gallery is missing. Run python scripts/prepare_all.py --only dog.") from exc
    except (RuntimeError, ValueError) as exc:
        logger.exception("Dog inference failed")
        raise HTTPException(500, "Dog inference could not complete. Check the server log.") from exc


@app.post("/api/floorplan/analyze")
async def analyze_floorplan_image(image: Annotated[UploadFile, File()]) -> dict:
    """Return predicted geometry in original image pixels without assuming a scale."""
    normalized = await decode_upload(image)
    from floorplan_backend.inference import analyze_floorplan

    started = time.perf_counter()
    try:
        async with inference_lock:
            with tempfile.TemporaryDirectory(prefix="floorplan_query_") as temporary:
                query_path = Path(temporary) / "plan.png"
                normalized.save(query_path)
                prediction = await run_in_threadpool(analyze_floorplan, query_path, max_side=768)
        sample = dict(prediction["sample"])
        sample["model"] = {**prediction["model"], "status": "live"}
        sample["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        # The browser retains the original upload for its image preview.
        sample.pop("image", None)
        return sample
    except FileNotFoundError as exc:
        raise HTTPException(503, "Floor-plan model is missing. Run python scripts/prepare_all.py --only floorplan.") from exc
    except (RuntimeError, ValueError) as exc:
        logger.exception("Floor-plan inference failed")
        raise HTTPException(500, "Floor-plan inference could not complete. Check the server log.") from exc


@app.exception_handler(404)
async def missing_resource(_request, _exception) -> JSONResponse:
    return JSONResponse({"detail": "This resource does not exist."}, status_code=404)


# Mount last so /api routes are handled before the HTML application.
app.mount("/", StaticFiles(directory=DIST, html=True), name="application")
