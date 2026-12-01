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
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
logger = logging.getLogger("model_apps")
app = FastAPI(title="Find My Dog and Room Planner", version="0.1.0")
inference_lock = asyncio.Lock()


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
