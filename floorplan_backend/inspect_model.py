"""Inspect actual official CubiCasa inference without changing its weights.

Run: python -m floorplan_backend.inspect_model
Only existing local assets are used. Hooks record shapes, not learned concepts
or attention maps. This is one-input execution evidence, not an accuracy or
hardware benchmark; the separate evaluator uses ground-truth annotations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .download_assets import COMMIT, WEIGHTS_SHA256
from .inference import (ICON_NAMES, ROOM_NAMES, VENDOR_ROOT, WEIGHTS_PATH,
                        build_sample, load_model, predict_masks)

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = PROJECT / "dist" / "data" / "floorplan" / "cubicasa_01.png"
DEFAULT_OUTPUT = PROJECT / "docs" / "model_inspection.json"
SALIENT_MODULES = [
    "conv1_", "maxpool", "r04",
    "maxpool1", "r13_a", "r13_b",
    "maxpool2", "r23_a", "r23_b",
    "maxpool3", "r33_a", "r33_b",
    "maxpool4", "r45_a", "r43_b",
    "upsample4", "r4_", "upsample3", "r3_", "upsample2", "r2_",
    "upsample1", "conv2_", "conv3_", "conv4_", "upsample", "sigmoid",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_summary(tensor: torch.Tensor) -> dict:
    data = tensor.detach()
    return {"shape": list(data.shape), "dtype": str(data.dtype), "device": str(data.device),
            "minimum": float(data.min()), "maximum": float(data.max()),
            "mean": float(data.mean()), "all_finite": bool(torch.isfinite(data).all())}


def class_histogram(mask: np.ndarray, names: list[str]) -> list[dict]:
    labels, counts = np.unique(mask, return_counts=True)
    return [{"class_id": int(label), "name": names[int(label)], "pixels": int(count)}
            for label, count in zip(labels, counts)]


def inspect_model(image_path: Path = DEFAULT_IMAGE, *, max_side: int = 768,
                  repeat_count: int = 3) -> dict:
    if not 1 <= repeat_count <= 10:
        raise ValueError("Use 1–10 uninstrumented repetitions.")
    image_path = Path(image_path).resolve()
    if not image_path.is_file() or not WEIGHTS_PATH.is_file():
        raise FileNotFoundError("Prepare the official local sample and checkpoint first with python scripts/prepare_all.py.")
    observed_hash = sha256(WEIGHTS_PATH)
    if observed_hash != WEIGHTS_SHA256:
        raise RuntimeError("The local checkpoint does not match the documented official SHA-256.")

    started = time.perf_counter()
    model = load_model(device="cpu")
    load_seconds = time.perf_counter() - started
    modules = dict(model.named_modules())
    if not all(name in modules for name in SALIENT_MODULES):
        raise RuntimeError("The expected official architecture modules changed; update this inspection explicitly.")
    observed, module_trace, handles = {}, [], []

    def capture_input(_module, args):
        observed["input"] = tensor_summary(args[0])

    def capture_module(name):
        def hook(module, args, output):
            module_trace.append({"order": len(module_trace) + 1, "module": name,
                                 "type": type(module).__name__,
                                 "input_shape": list(args[0].shape),
                                 "output_shape": list(output.shape)})
        return hook

    def capture_output(_module, _args, output):
        observed["output"] = tensor_summary(output)
        observed["output_groups"] = {
            "junction_heatmaps": {**tensor_summary(output[:, :21]), "channel_slice": "0:21",
                                  "activation": "sigmoid applied inside the official forward method",
                                  "used_by_current_exporter": False},
            "room_logits": {**tensor_summary(output[:, 21:33]), "channel_slice": "21:33",
                            "activation": "raw logits; semantic softmax is applied in predict_masks",
                            "used_by_current_exporter": True},
            "icon_logits": {**tensor_summary(output[:, 33:44]), "channel_slice": "33:44",
                            "activation": "raw logits; semantic softmax is applied in predict_masks",
                            "used_by_current_exporter": True},
        }

    handles.append(model.register_forward_pre_hook(capture_input))
    for name in SALIENT_MODULES:
        handles.append(modules[name].register_forward_hook(capture_module(name)))
    handles.append(model.register_forward_hook(capture_output))
    try:
        instrumented_started = time.perf_counter()
        result = predict_masks(image_path, max_side=max_side, device="cpu")
        instrumented_wall_seconds = time.perf_counter() - instrumented_started
    finally:
        for handle in handles:
            handle.remove()

    # Verify the documented decoding contract against tensors from this run.
    assert observed["input"]["shape"][:2] == [1, 3]
    assert observed["input"]["minimum"] >= -1 and observed["input"]["maximum"] <= 1
    assert observed["output"]["shape"][:2] == [1, 44]
    assert observed["output"]["all_finite"]
    assert observed["output_groups"]["junction_heatmaps"]["minimum"] >= 0
    assert observed["output_groups"]["junction_heatmaps"]["maximum"] <= 1
    assert int(result["room_mask"].max()) < len(ROOM_NAMES)
    assert int(result["icon_mask"].max()) < len(ICON_NAMES)

    polygon_started = time.perf_counter()
    sample = build_sample(result, sample_id="inspection", name="Actual CubiCasa inspection input")
    polygon_seconds = time.perf_counter() - polygon_started
    repeat_seconds, repeat_wall_seconds = [], []
    for _ in range(repeat_count):
        repeat_started = time.perf_counter()
        repeat = predict_masks(image_path, max_side=max_side, device="cpu")
        repeat_wall_seconds.append(time.perf_counter() - repeat_started)
        repeat_seconds.append(repeat["inference"]["inferenceSeconds"])
        assert np.array_equal(result["room_mask"], repeat["room_mask"])
        assert np.array_equal(result["icon_mask"], repeat["icon_mask"])

    image_width, image_height = result["image"].size
    source_path = VENDOR_ROOT / "floortrans" / "models" / "hg_furukawa_original.py"
    try:
        relative_image = image_path.relative_to(PROJECT).as_posix()
    except ValueError:
        relative_image = image_path.name
    groups = ["rooms", "walls", "doors", "windows", "fixtures"]
    return {
        "schema_version": 1, "recorded_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Actual CPU tensor-path inspection on one existing real sample; not an accuracy benchmark.",
        "model": {"architecture": "hg_furukawa_original", "source_commit": COMMIT,
                  "source_url": f"https://github.com/CubiCasa/CubiCasa5k/blob/{COMMIT}/floortrans/models/hg_furukawa_original.py",
                  "source_sha256": sha256(source_path), "checkpoint_sha256": observed_hash,
                  "checkpoint_bytes": WEIGHTS_PATH.stat().st_size,
                  "total_parameters": sum(p.numel() for p in model.parameters()),
                  "parameters_with_requires_grad_flag": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "buffer_elements": sum(b.numel() for b in model.buffers()),
                  "evaluation_mode": not model.training,
                  "strict_complete_checkpoint_loading": True,
                  "training_or_finetuning_performed": False,
                  "gradient_note": "Inference runs inside torch.inference_mode(); requires_grad flags do not mean training occurred."},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "pillow": Image.__version__,
                    "platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads()},
        "sample": {"path": relative_image, "sha256": sha256(image_path),
                   "original_image_size": {"width": image_width, "height": image_height},
                   "max_side": max_side, "normalization": "2 * float32_RGB / 255 - 1",
                   "physical_scale": "Not inferred; user calibration is required."},
        **observed, "salient_module_trace": module_trace,
        "skip_connections": [{"deep": "upsample4", "lateral": "r43_b", "fused_output": "r4_"},
                             {"deep": "upsample3", "lateral": "r33_b", "fused_output": "r3_"},
                             {"deep": "upsample2", "lateral": "r23_b", "fused_output": "r2_"},
                             {"deep": "upsample1", "lateral": "r13_b", "fused_output": "conv2_"}],
        "skip_connection_note": "The official _upsample_add bilinearly resizes a deep feature only when needed, then adds its same-size lateral feature. Hooks show modules around additions, not a new model graph.",
        "decoded_masks": {"shape": list(result["room_mask"].shape),
                          "room_classes_present": class_histogram(result["room_mask"], ROOM_NAMES),
                          "icon_classes_present": class_histogram(result["icon_mask"], ICON_NAMES),
                          "room_softmax_maximum_range": [float(result["room_confidence"].min()), float(result["room_confidence"].max())],
                          "icon_softmax_maximum_range": [float(result["icon_confidence"].min()), float(result["icon_confidence"].max())],
                          "confidence_note": "Softmax values are not calibrated geometry-correctness probabilities."},
        "polygon_export": {"feature_counts": {group: len(sample[group]) for group in groups},
                           "hole_counts": {group: sum(len(f.get("holes", [])) for f in sample[group]) for group in groups},
                           "vertex_counts": {group: sum(len(f["polygon"]) for f in sample[group]) for group in groups},
                           "coordinate_system": "Original image pixels; origin at top left.",
                           "layout_optimizer_called": False},
        "timing_seconds": {
            "model_load_call": round(load_seconds, 6),
            "model_load_scope": "load_model call in this process; architecture construction, checkpoint load and CPU eval setup if not already cached; no download.",
            "instrumented_predict_wall": round(instrumented_wall_seconds, 6),
            "instrumented_predict_scope": "Image decoding, resize/normalization, cached load, network with hooks and tensor reductions, full-resolution semantic decoding; not a clean forward benchmark.",
            "polygon_export": round(polygon_seconds, 6),
            "polygon_export_scope": "build_sample contour finding, simplification, hole retention, tiny-component filtering and per-region confidence; no JSON serialization or layout search.",
            "uninstrumented_network_and_semantic_repeats": repeat_seconds,
            "uninstrumented_network_and_semantic_median": round(statistics.median(repeat_seconds), 6),
            "uninstrumented_network_and_semantic_scope": "Existing predict_masks inferenceSeconds: network forward, full-resolution interpolation, softmax and argmax; excludes image/model loading, contour export and HTTP overhead. Values inherit that function's millisecond rounding.",
            "uninstrumented_predict_wall_repeats": [round(x, 6) for x in repeat_wall_seconds],
            "repeat_masks_identical": True,
            "measurement_limit": "Single input on this CPU, potentially sharing resources with other tasks; not a general performance benchmark or browser latency."},
        "limits": ["No ground-truth accuracy metric is calculated by this inspection.",
                   "The 21 junction heatmaps are emitted but not used by this semantic-contour exporter.",
                   "Semantic regions and simplified polygons can contain errors, thin-object loss or invalid/self-touching rings.",
                   "No room dimensions, door swing, furniture layout, natural-language understanding or layout-quality score is produced by this neural model."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    report = inspect_model(args.image, max_side=args.max_side, repeat_count=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(args.output), "parameters": report["model"]["total_parameters"],
                      "input_shape": report["input"]["shape"], "output_shape": report["output"]["shape"],
                      "modules_observed": len(report["salient_module_trace"]),
                      "repeat_masks_identical": report["timing_seconds"]["repeat_masks_identical"]}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
