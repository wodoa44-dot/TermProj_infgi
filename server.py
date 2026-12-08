"""Room Planner HTML and bounded local CubiCasa inference. No import-time downloads."""
from __future__ import annotations
import asyncio
import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

ROOT=Path(__file__).resolve().parent
DIST=ROOT/"dist"
MAX_UPLOAD_BYTES=12*1024*1024
MAX_IMAGE_PIXELS=30_000_000
logger=logging.getLogger("room_planner")
app=FastAPI(title="Room Planner",version="0.2.0")
allowed_origins=[v.strip() for v in os.environ.get("FIELDWORK_ALLOWED_ORIGINS","").split(",") if v.strip()]
if allowed_origins:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware,allow_origins=allowed_origins,allow_methods=["GET","POST"],allow_headers=["Content-Type"],allow_credentials=False)
inference_lock=asyncio.Lock()

@app.get("/RoomPlanner.html", include_in_schema=False)
@app.get("/standalone.html")
def standalone_html():
    path=ROOT/"RoomPlanner.html"
    if not path.is_file():raise HTTPException(404,"Build the standalone HTML first.")
    return FileResponse(path,media_type="text/html")

@app.get("/RoomPlannerLearned.html", include_in_schema=False)
def learned_standalone_html():
    path=ROOT/"RoomPlannerLearned.html"
    if not path.is_file():raise HTTPException(404,"Build the learned standalone HTML first.")
    return FileResponse(path,media_type="text/html")

@app.get("/RoomPlannerAdapted.html", include_in_schema=False)
def adapted_standalone_html():
    path = ROOT / "RoomPlannerAdapted.html"
    if not path.is_file():
        raise HTTPException(404, "Build the native-data standalone HTML first.")
    return FileResponse(path, media_type="text/html")


@app.get("/RoomPlannerAdaptation.html", include_in_schema=False)
def adaptation_comparison_html():
    path = ROOT / "RoomPlannerAdaptation.html"
    if not path.is_file():
        raise HTTPException(404, "Build the adaptation comparison first.")
    return FileResponse(path, media_type="text/html")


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
def health():
    weights=ROOT/"floorplan_backend/weights/model_best_val_loss_var.pkl"
    structure_weights=ROOT/"floorplan_backend/weights/hawpv3-imagenet-03a84.pth"
    structure_ready=weights.is_file() and structure_weights.is_file() and (ROOT/"docs/structure_improvement/decision.json").is_file()
    # Preserve the established top-level health contract. Optional model
    # readiness belongs to the existing floorplan application information.
    return {"status":"ok","application":"Room Planner","mode":"local_inference",
            "floorplan":{"status":"ready" if weights.is_file() else "not_prepared",
                         "model":"CubiCasa5K / hg_furukawa_original",
                         "structure":{"status":"ready" if structure_ready else "not_prepared",
                                      "mode":"optional","models":["CubiCasa5K","HAWPv3"]},
                         "final":{"status":"ready" if structure_ready else "not_prepared",
                                  "modelId":"room-planner-structural-final-v1"},
                         "learned":{"status":"ready" if structure_ready and (ROOT/"assets/gate_pilot/joint.npz").is_file() and (ROOT/"assets/gate_pilot/manifest.json").is_file() else "not_prepared", "modelId":"room-planner-learned-joint-skv4-pilot-v1"},
                         "adapted":{"status":"ready" if structure_ready and all((ROOT/"assets/adaptation_v2"/name).is_file() for name in ("manifest.json","data_aligned.npz","anchored.npz")) else "not_prepared",
                                    "modelId":"room-planner-native-adaptation-v2"}},
            "uploads":"Processed temporarily and deleted after inference."}

@app.post("/api/floorplan/analyze")
async def analyze_floorplan_image(image: Annotated[UploadFile, File()], include_structure: bool = Query(False),
                                  structure_version: int = Query(1, ge=1, le=3),
                                  model_profile: Literal["established", "final", "learned_joint", "adapted"] = Query("established")) -> dict:
    """Return predicted geometry in original image pixels without assuming a scale."""
    normalized = await decode_upload(image)
    from floorplan_backend.recognition_service import analyze_current_floorplan as analyze_floorplan
    if model_profile == "final":
        from floorplan_backend.final_model import analyze_final as analyze_floorplan
    elif model_profile == "learned_joint":
        from floorplan_backend.gate_learning.service import analyze_learned
        def analyze_floorplan(path, *, max_side):
            return analyze_learned(path, max_side=max_side, device=os.environ.get("ROOM_PLANNER_DEVICE", "cpu"))
    elif model_profile == "adapted":
        from floorplan_backend.adaptation_v2.service import analyze_adapted
        def analyze_floorplan(path, *, max_side):
            return analyze_adapted(path, max_side=max_side, device=os.environ.get("ROOM_PLANNER_DEVICE", "cpu"))
    elif include_structure:
        from floorplan_backend.structure_service import analyze_with_structure as analyze_floorplan
        if structure_version == 2:
            from floorplan_backend.topology_service import analyze_with_topology as analyze_floorplan
        elif structure_version == 3:
            from floorplan_backend.fragment_service import analyze_with_fragments as analyze_floorplan

    started = time.perf_counter()
    try:
        async with inference_lock:
            with tempfile.TemporaryDirectory(prefix="floorplan_query_") as temporary:
                query_path = Path(temporary) / "plan.png"
                normalized.save(query_path)
                prediction = await run_in_threadpool(analyze_floorplan, query_path, max_side=768)
        sample = dict(prediction["sample"])
        sample["model"] = {**prediction["model"], "status": "live"}
        if model_profile in ("final", "learned_joint", "adapted"):
            sample["referenceWallGeometry"] = prediction["reference"]
        sample["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        # The browser retains the original upload for its image preview.
        sample.pop("image", None)
        return sample
    except FileNotFoundError as exc:
        if include_structure or model_profile in ("final", "learned_joint", "adapted"):
            raise HTTPException(503, "Prepare both models: python scripts/prepare_inference.py and python scripts/prepare_structure_assets.py. Structural evaluation records must also be present.") from exc
        raise HTTPException(503, "Floor-plan model is missing. Run python scripts/prepare_inference.py.") from exc
    except (RuntimeError, ValueError) as exc:
        logger.exception("Floor-plan inference failed")
        raise HTTPException(500, "Floor-plan inference could not complete. Check the server log.") from exc


@app.exception_handler(404)
async def missing_resource(_request,_exception):
    return JSONResponse({"detail":"This resource does not exist."},status_code=404)

app.mount("/",StaticFiles(directory=DIST,html=True),name="room_planner")
