"""Evaluate unchanged CubiCasa weights on a fixed, explicitly split manifest.

No downloads, demo rewrites, training or automatic holdout selection occur.
Development example:
  python -m floorplan_backend.evaluate --manifest docs/model_evaluation/manifest.json
    --data-root floorplan_backend/data/evaluation --partition development
    --max-side 768 --output docs/model_evaluation/development_768.json
    --artifact-dir floorplan_backend/data/evaluation/results/dev768

Holdout requires --selection-file with partition=development, selected_max_side,
and development_reports=[{path,sha256}]. The selected setting must occur in the
verified development reports; --max-side cannot override it.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO_FOLDERS = {"high_quality_architectural/1191", "high_quality_architectural/2536", "high_quality_architectural/2530"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _integer_array(value, label):
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"{label} must contain finite integer-valued labels/counts")
    if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
        raise ValueError(f"{label} must contain finite integer-valued labels/counts")
    return array.astype(np.int64)


def confusion_matrix_checked(truth, predicted, classes):
    """Validate label maps before using the original confusion-count helper.

    Out-of-range ground-truth pixels are ignored. Invalid predictions are
    rejected even on ignored pixels, rather than producing a malformed matrix.
    """
    if not isinstance(classes, int) or isinstance(classes,bool) or classes < 1:
        raise ValueError("classes must be a positive integer")
    truth = _integer_array(truth, "Ground truth")
    predicted = _integer_array(predicted, "Prediction")
    if truth.ndim != 2 or predicted.ndim != 2 or truth.shape != predicted.shape:
        raise ValueError("Ground truth and prediction must have the same two-dimensional shape")
    if np.any(predicted < 0) or np.any(predicted >= classes):
        raise ValueError("Prediction labels must lie in [0, classes)")
    from .build_demo import confusion_matrix
    return confusion_matrix(truth, predicted, classes).astype(np.int64)


def metrics_from_confusion(matrix, names):
    """Aggregate by pixels; absent denominators are null, not artificial zeros.

    IoU includes classes present in either truth or prediction. Precision is
    null when nothing is predicted for a class; recall is null when that class
    has no ground-truth support. Macro values exclude their null denominators.
    """
    matrix = _integer_array(matrix, "Confusion matrix")
    names = list(names)
    if matrix.shape != (len(names), len(names)) or np.any(matrix < 0):
        raise ValueError("Confusion matrix must be square, nonnegative and match the class names")
    if len(set(names)) != len(names) or not names:
        raise ValueError("Class names must be nonempty and unique")
    from .build_demo import segmentation_metrics
    result = segmentation_metrics(matrix, names)
    true_positive = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = {name: round(float(true_positive[i] / predicted[i]), 6) if predicted[i] else None for i, name in enumerate(names)}
    recall = {name: round(float(true_positive[i] / support[i]), 6) if support[i] else None for i, name in enumerate(names)}
    mean = lambda values: round(float(np.mean([x for x in values if x is not None])), 6) if any(x is not None for x in values) else None
    result.update({"pixelAccuracy": result["pixelAccuracy"] if matrix.sum() else None,
                   "classPrecision": precision, "classRecall": recall,
                   "classSupportPixels": {name: int(support[i]) for i, name in enumerate(names)},
                   "classPredictedPixels": {name: int(predicted[i]) for i, name in enumerate(names)},
                   "macroPrecision": mean(precision.values()), "macroRecall": mean(recall.values()),
                   "evaluatedPixels": int(matrix.sum()),
                   "zeroDenominatorPolicy": "Undefined precision/recall and absent-union IoU are null. Each macro excludes its null values; IoU includes truth-or-prediction presence."})
    return result


def aggregate_confusions(matrices, names):
    matrices = list(matrices)
    if not matrices:
        raise ValueError("At least one image confusion matrix is required")
    checked = [_integer_array(matrix, "Image confusion matrix") for matrix in matrices]
    for matrix in checked:
        if matrix.shape != (len(names), len(names)) or np.any(matrix < 0):
            raise ValueError("Every image confusion matrix must match the class names and contain nonnegative counts")
    return metrics_from_confusion(np.sum(checked, axis=0, dtype=np.int64), names)


def bootstrap_intervals(matrices, names, repetitions=1000, seed=2039):
    """Seeded image-level percentile intervals, descriptive for this subset."""
    matrices = list(matrices)
    aggregate_confusions(matrices, names)
    if not isinstance(repetitions, int) or repetitions < 0:
        raise ValueError("Bootstrap repetitions must be a nonnegative integer")
    scope = "Descriptive image-resampling variability for this fixed convenience subset; not a population-generalization confidence guarantee. Images, not individual pixels, are resampled."
    if repetitions == 0:
        return {"enabled": False, "scope": scope}
    stack = np.stack(matrices).astype(np.int64)
    generator = np.random.default_rng(seed)
    values = {key: [] for key in ["meanIoU", "meanIoUExcludingBackground", "pixelAccuracy"]}
    for _ in range(repetitions):
        indices = generator.integers(0, len(stack), size=len(stack))
        metric = metrics_from_confusion(stack[indices].sum(axis=0), names)
        for key in values:
            if metric[key] is not None:
                values[key].append(metric[key])
    intervals = {}
    for key, samples in values.items():
        intervals[key] = {"lower": round(float(np.percentile(samples, 2.5)), 6) if samples else None,
                          "upper": round(float(np.percentile(samples, 97.5)), 6) if samples else None,
                          "definedReplicates": len(samples)}
    return {"enabled": True, "method": "Image-level percentile bootstrap", "level": 0.95,
            "repetitions": repetitions, "seed": seed, "imageCount": len(matrices), "intervals": intervals, "scope": scope}


def _within_root(root, relative):
    relative = Path(str(relative).replace("\\", "/"))
    if relative.is_absolute():
        raise ValueError("Evaluation sample paths must be relative to the data root")
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Evaluation sample paths must remain inside the data root")
    return result


def load_manifest(path, data_root, partition):
    """Validate all split metadata, then verify only the requested files."""
    path, data_root = Path(path), Path(data_root).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schemaVersion") != 1 or not isinstance(manifest.get("samples"), list):
        raise ValueError("Expected a schemaVersion=1 evaluation manifest with a samples list")
    if partition not in {"development", "holdout"}:
        raise ValueError("Choose development or holdout")
    ids, folders, image_hashes, selected = set(), set(), {}, []
    for source in manifest["samples"]:
        item = dict(source)
        item["official_folder"] = str(item.get("official_folder", item.get("officialFolder", ""))).replace("\\", "/").strip("/")
        role, split = item.get("partition"), item.get("split")
        if role not in {"development", "holdout"} or split != {"development": "val", "holdout": "test"}.get(role):
            raise ValueError("Development must use official val and holdout must use official test")
        if not item.get("id") or item["id"] in ids or not item["official_folder"] or item["official_folder"] in folders:
            raise ValueError("Evaluation sample IDs and official folders must be nonempty and unique")
        ids.add(item["id"]); folders.add(item["official_folder"])
        if role == "holdout" and item["official_folder"] in DEMO_FOLDERS:
            raise ValueError("Holdout must exclude the three original demonstration folders")
        for key in ["image", "annotation"]:
            if not item.get(key):
                raise ValueError(f"Missing sample {key} path")
            _within_root(data_root, item[key])
        image_hash = item.get("image_sha256")
        if image_hash and image_hash in image_hashes and image_hashes[image_hash] != role:
            raise ValueError("Development and holdout must not share the same image hash")
        if image_hash:
            image_hashes[image_hash] = role
        if role == partition:
            for key in ["image", "annotation"]:
                sample_path = _within_root(data_root, item[key])
                expected = item.get(f"{key}_sha256")
                if not isinstance(expected, str) or len(expected) != 64:
                    raise ValueError(f"Sample {key} requires a SHA256 in the manifest")
                observed = sha256_file(sample_path)
                if observed != expected:
                    raise ValueError(f"Checksum mismatch for {item['id']} {key}")
            selected.append(item)
    if not selected:
        raise ValueError(f"Manifest contains no {partition} samples")
    return manifest, selected


def load_selection(path, manifest_sha256):
    """Require a recorded development-only setting before holdout inference."""
    path = Path(path).resolve()
    selection = json.loads(path.read_text(encoding="utf-8"))
    side = selection.get("selected_max_side")
    if selection.get("partition") != "development" or not isinstance(side, int) or not 128 <= side <= 2048:
        raise ValueError("Selection must declare a development-chosen selected_max_side")
    reports = selection.get("development_reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("Selection must reference hashed development reports")
    tested = set()
    for entry in reports:
        report_path = (path.parent / entry["path"]).resolve()
        if sha256_file(report_path) != entry.get("sha256"):
            raise ValueError("Selected development report checksum mismatch")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("partition") != "development" or report.get("manifestSha256") != manifest_sha256:
            raise ValueError("Selection reports must be development results from the exact evaluation manifest")
        tested.add(report.get("maxInputSide"))
    if side not in tested:
        raise ValueError("Selected input size was not evaluated in a referenced development report")
    return selection


def load_ground_truth(annotation, height, width):
    """Use the same original SVG rasterizer as the preserved demo evaluation."""
    from .inference import VENDOR_ROOT
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    from floortrans.loaders.house import House
    truth = House(str(annotation), height, width).get_segmentation_tensor()
    return _integer_array(truth[0], "Room ground truth"), _integer_array(truth[1], "Icon ground truth")


def memory_snapshot():
    """Process-wide RSS/high-water readings, never labeled per-model allocation."""
    result = {"rssBytes": None, "peakRssBytes": None,
              "scope": "Process-wide memory including interpreter, imports, model, predictions, annotations and artifacts. High-water mark is since process start; not isolated per-image inference allocation."}
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in ["PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"]]
            data = Counters(); data.cb = ctypes.sizeof(data)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True); api = ctypes.WinDLL("psapi", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
                result.update(rssBytes=int(data.WorkingSetSize), peakRssBytes=int(data.PeakWorkingSetSize), source="Windows GetProcessMemoryInfo")
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result.update(peakRssBytes=int(peak * (1 if sys.platform == "darwin" else 1024)), source="getrusage ru_maxrss")
            statm = Path("/proc/self/statm")
            if statm.exists():
                result["rssBytes"] = int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, ImportError, AttributeError):
        result["source"] = "Unavailable on this runtime"
    return result


def export_artifacts(directory, sample_id, image, room_prediction, icon_prediction, room_truth, icon_truth):
    """Save original-size labels and a clearly labeled color/error inspection."""
    from PIL import Image, ImageDraw, ImageFont
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in sample_id)
    if not safe_id:
        raise ValueError("Sample identifier cannot be used for artifact names")
    palette = np.array([[255,255,255],[100,173,128],[38,51,65],[237,183,80],[102,177,219],[160,128,208],[90,189,184],[231,142,140],[125,133,145],[183,157,117],[146,165,88],[210,141,182]], dtype=np.uint8)
    paths = {}
    for name, array in [("predictedRooms",room_prediction),("predictedIcons",icon_prediction),("groundTruthRooms",room_truth),("groundTruthIcons",icon_truth)]:
        destination = directory / f"{safe_id}_{name}.png"
        Image.fromarray(np.asarray(array,dtype=np.uint8)).save(destination)
        paths[name] = str(destination.relative_to(ROOT)) if destination.is_relative_to(ROOT) else str(destination)
    tile_width = 360
    tile_height = max(100, min(420, round(image.height * tile_width / image.width)))
    sheet = Image.new("RGB", (tile_width*4, (tile_height+30)*2), "white")
    drawing = ImageDraw.Draw(sheet); font = ImageFont.load_default(size=16)
    for row, (prediction, truth, label) in enumerate([(room_prediction,room_truth,"Rooms"),(icon_prediction,icon_truth,"Icons")]):
        error = np.full((*truth.shape,3),255,dtype=np.uint8); error[truth!=prediction] = [210,35,100]
        panels = [image,Image.fromarray(palette[np.asarray(prediction,dtype=int)%len(palette)]),Image.fromarray(palette[np.asarray(truth,dtype=int)%len(palette)]),Image.fromarray(error)]
        for column, (panel, title) in enumerate(zip(panels,["Original input",f"{label}: prediction",f"{label}: official SVG truth",f"{label}: error pixels"])):
            thumb = panel.convert("RGB"); thumb.thumbnail((tile_width,tile_height),Image.Resampling.BILINEAR if column==0 else Image.Resampling.NEAREST)
            x,y = column*tile_width,row*(tile_height+30)
            drawing.text((x+5,y+5),title,fill="black",font=font); sheet.paste(thumb,(x,y+30))
    destination = directory / f"{safe_id}_comparison.png"; sheet.save(destination)
    paths["colorComparison"] = str(destination.relative_to(ROOT)) if destination.is_relative_to(ROOT) else str(destination)
    return paths


def _environment():
    result = {"python": platform.python_version(), "system": platform.platform(), "processor": platform.processor(), "packages": {}}
    for package in ["torch", "torchvision", "numpy", "Pillow", "opencv-python-headless", "scipy", "scikit-image", "shapely"]:
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None
    return result


def evaluate(manifest_path, data_root, partition, output, max_side=None, artifact_dir=None, bootstrap=1000, seed=2039, selection_file=None, device="cpu"):
    """Run only the chosen partition; the caller controls expensive execution."""
    manifest_path, data_root, output = Path(manifest_path), Path(data_root).resolve(), Path(output)
    manifest_hash = sha256_file(manifest_path)
    selection = None
    if partition == "holdout":
        if selection_file is None:
            raise ValueError("Holdout inference requires a finalized --selection-file")
        selection = load_selection(selection_file, manifest_hash)
        if max_side is not None and max_side != selection["selected_max_side"]:
            raise ValueError("Holdout max-side cannot override the finalized development selection")
        max_side = selection["selected_max_side"]
    else:
        max_side = 768 if max_side is None else max_side
    if not isinstance(max_side,int) or not 128 <= max_side <= 2048:
        raise ValueError("max-side must be an integer between128 and2048")
    manifest, records = load_manifest(manifest_path, data_root, partition)
    from .inference import predict_masks, ROOM_NAMES, ICON_NAMES, WEIGHTS_PATH, VENDOR_ROOT, model_metadata
    from .download_assets import WEIGHTS_SHA256, COMMIT
    checkpoint_hash = sha256_file(WEIGHTS_PATH)
    if checkpoint_hash != WEIGHTS_SHA256:
        raise ValueError("Checkpoint differs from the official unchanged weights")
    sources = [Path(__file__), Path(__file__).with_name("inference.py"), Path(__file__).with_name("build_demo.py"),
               VENDOR_ROOT/"floortrans/models/hg_furukawa_original.py",VENDOR_ROOT/"floortrans/models/model_1427.py",
               VENDOR_ROOT/"floortrans/loaders/house.py",VENDOR_ROOT/"floortrans/loaders/svg_utils.py"]
    source_hashes = {str(path.relative_to(ROOT)):sha256_file(path) for path in sources}
    started = time.perf_counter(); samples=[]; room_matrices=[]; icon_matrices=[]
    for record in records:
        sample_started=time.perf_counter(); before=memory_snapshot()
        result=predict_masks(_within_root(data_root,record["image"]),max_side=max_side,device=device)
        after_prediction=memory_snapshot(); width,height=result["image"].size
        room_truth,icon_truth=load_ground_truth(_within_root(data_root,record["annotation"]),height,width)
        room_matrix=confusion_matrix_checked(room_truth,result["room_mask"],len(ROOM_NAMES))
        icon_matrix=confusion_matrix_checked(icon_truth,result["icon_mask"],len(ICON_NAMES))
        room_matrices.append(room_matrix);icon_matrices.append(icon_matrix)
        artifacts=export_artifacts(Path(artifact_dir).resolve(),record["id"],result["image"],result["room_mask"],result["icon_mask"],room_truth,icon_truth) if artifact_dir else {}
        sample={"id":record["id"],"officialFolder":record["official_folder"],"split":record["split"],
                "image":record["image"],"annotation":record["annotation"],"imageSha256":record["image_sha256"],"annotationSha256":record["annotation_sha256"],
                "rooms":metrics_from_confusion(room_matrix,ROOM_NAMES),"icons":metrics_from_confusion(icon_matrix,ICON_NAMES),
                "ignoredGroundTruthPixels":{"rooms":int(np.count_nonzero((room_truth<0)|(room_truth>=len(ROOM_NAMES)))),"icons":int(np.count_nonzero((icon_truth<0)|(icon_truth>=len(ICON_NAMES))))},
                "runtime":{**result["inference"],"wholeSampleSeconds":round(time.perf_counter()-sample_started,6),
                    "wholeSampleScope":"Image prediction, SVG parsing, scoring and optional artifact export; model import and initial checkpoint hashing are outside this timer."},
                "memory":{"before":before,"afterPrediction":after_prediction,"afterScoringAndExport":memory_snapshot()},"artifacts":artifacts}
        samples.append(sample)
        print(json.dumps({"sample":record["id"],"partition":partition,"maxInputSide":max_side,"roomMeanIoU":sample["rooms"]["meanIoU"],"iconMeanIoU":sample["icons"]["meanIoU"],"inferenceSeconds":result["inference"]["inferenceSeconds"]},allow_nan=False),flush=True)
        del result,room_truth,icon_truth
    report={"schemaVersion":1,"generatedAtUtc":datetime.now(timezone.utc).isoformat(),"partition":partition,"maxInputSide":max_side,
            "manifestSha256":manifest_hash,"dataset":manifest.get("dataset",{}),"selectionProtocol":manifest.get("selection",{}),
            "model":{**model_metadata(status="evaluated"),"upstreamCommit":COMMIT,"checkpointSha256":checkpoint_hash,"checkpointBytes":WEIGHTS_PATH.stat().st_size},
            "sourceSha256":source_hashes,"environment":_environment(),"imageCount":len(samples),
            "aggregate":{"rooms":aggregate_confusions(room_matrices,ROOM_NAMES),"icons":aggregate_confusions(icon_matrices,ICON_NAMES)},
            "bootstrapCI":{"rooms":bootstrap_intervals(room_matrices,ROOM_NAMES,bootstrap,seed),"icons":bootstrap_intervals(icon_matrices,ICON_NAMES,bootstrap,seed)},
            "samples":samples,"runtime":{"evaluationLoopSeconds":round(time.perf_counter()-started,6),
                "scope":"Image loop and bootstrap; excludes module imports, manifest/checkpoint/source verification. Inference timers are network and semantic decode only, per the existing wrapper.",
                "inferenceSeconds":{"total":round(sum(s["runtime"]["inferenceSeconds"] for s in samples),6),"median":round(float(np.median([s["runtime"]["inferenceSeconds"] for s in samples])),6),"p95":round(float(np.percentile([s["runtime"]["inferenceSeconds"] for s in samples],95)),6)}},
            "memory":memory_snapshot(),"frozenDevelopmentSelection":selection,
            "limitations":["Fixed convenience subsets of official val/test, not the complete benchmark or a representative population sample.",
                "Unchanged official checkpoint; no training, fine-tuning or rotation ensemble. Input resolution is the only setting compared.",
                "Raw semantic masks are scored against original SVG rasterization; UI polygon quality and furniture-layout quality are separate.",
                "Aggregate confusion matrices weight by pixels; aggregate mIoU is not the mean of per-image mIoUs.",
                "Softmax confidence and pixel accuracy are not physical safety or identity probabilities."]}
    if selection_file:
        report["selectionSha256"]=sha256_file(selection_file)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--partition",choices=["development","holdout"],required=True);parser.add_argument("--max-side",type=int)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--artifact-dir",type=Path)
    parser.add_argument("--bootstrap",type=int,default=1000);parser.add_argument("--seed",type=int,default=2039)
    parser.add_argument("--selection-file",type=Path);parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    try:
        report=evaluate(args.manifest,args.data_root,args.partition,args.output,args.max_side,args.artifact_dir,args.bootstrap,args.seed,args.selection_file,args.device)
    except (OSError,ValueError) as error:
        parser.exit(2,f"Evaluation stopped: {error}\n")
    print(json.dumps({"output":str(args.output),"partition":report["partition"],"images":report["imageCount"],"roomMeanIoU":report["aggregate"]["rooms"]["meanIoU"],"iconMeanIoU":report["aggregate"]["icons"]["meanIoU"]},allow_nan=False),flush=True)


if __name__=="__main__":
    main()
