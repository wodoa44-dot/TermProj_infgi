"""Optional graph-driven Room Planner service; no import-time model download."""
import os,tempfile,time
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI,File,UploadFile,HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from server import app as legacy_app,decode_upload,inference_lock,allowed_origins,logger,ROOT
from floorplan_backend.wall_graph_integration.study import WORK
from floorplan_backend.graph_planner_integration.geometry import MODEL_ID

app=FastAPI(title="Room Planner with refined wall graphs",version="0.3.0")
if allowed_origins:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware,allow_origins=allowed_origins,allow_methods=["GET","POST"],
        allow_headers=["Content-Type"],allow_credentials=False)


@app.get("/RoomPlannerGraph.html",include_in_schema=False)
def standalone():
    path=ROOT/"RoomPlannerGraph.html"
    if not path.is_file():raise HTTPException(404,"Build the graph-driven standalone HTML first.")
    return FileResponse(path,media_type="text/html")


@app.get("/api/graph-health")
def health():
    required=["floorplan_backend/weights/model_best_val_loss_var.pkl",
        "floorplan_backend/weights/hawpv3-imagenet-03a84.pth","assets/wall_point_refinement/fusion_scaled_keep.npz",
        "assets/adaptation_v2/anchored.npz","docs/wall_graph_integration/selection.json"]
    return {"status":"ready" if all((ROOT/p).is_file() for p in required) else "not_prepared",
        "application":"Room Planner","modelId":MODEL_ID,"downloadsDuringInference":False,
        "uploads":"Temporary processing below the isolated AIDC project; files deleted after inference."}


@app.post("/api/floorplan/graph/analyze")
async def analyze(image:Annotated[UploadFile,File()]):
    normalized=await decode_upload(image)
    from floorplan_backend.graph_planner_integration.service import analyze_graph
    started=time.perf_counter()
    try:
        async with inference_lock:
            directory=WORK/"private/graph_planner_uploads";directory.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="query_",dir=directory) as temporary:
                path=Path(temporary)/"plan.png";normalized.save(path)
                prediction=await run_in_threadpool(analyze_graph,path,os.environ.get("ROOM_PLANNER_DEVICE","cpu"))
        sample=dict(prediction["sample"]);sample.pop("image",None)
        sample.update(model=prediction["model"],elapsed_seconds=round(time.perf_counter()-started,3))
        return sample
    except FileNotFoundError as exc:
        raise HTTPException(503,"Prepare official CNN/HAWP checkpoints and retain the selected public point/wall weights. No download is attempted during inference.") from exc
    except (ValueError,RuntimeError) as exc:
        logger.exception("Graph planner inference failed")
        raise HTTPException(500,"Graph inference could not complete. Check the local server log.") from exc


# New routes precede the unchanged legacy application and its static catch-all.
app.mount("/",legacy_app)
