"""Run the official ImageNet-pretrained HAWPv3 line model on CPU or CUDA.

The inference subset retains upstream numerical methods and strictly loads all
checkpoint keys. Preparation is explicit; browser samples do not run this model.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT / "weights/hawpv3-imagenet-03a84.pth"
WEIGHTS_URL = "https://github.com/cherubicXN/hawp-torchhub/releases/download/HAWPv3/hawpv3-imagenet-03a84.pth"
WEIGHTS_MD5 = "03a8400e9474320f2b42973d1ba19487"
WEIGHTS_SHA256 = "b722673e5f8de6b8a5fc44b560a96f97cafa367f8958f436d2e93c74f0619dc1"
UPSTREAM_COMMIT = "92ae446875ef9296fc95de7313519aabd638ebb5"


def model_configuration():
    """Resolve official hawpv3.yaml plus the USE_INIT_LINES=True default."""
    namespace = SimpleNamespace
    return namespace(
        ENCODER=namespace(DIS_TH=2),
        MODEL=namespace(
            HEAD_SIZE=[[3], [1], [1], [2], [2]], OUT_FEATURE_CHANNELS=256,
            USE_LINE_HEATMAP=True,
            HGNETS=namespace(INPLANES=64, DEPTH=4, NUM_STACKS=2, NUM_BLOCKS=1),
            LOI_POOLING=namespace(
                USE_INIT_LINES=True, NUM_POINTS=32, DIM_JUNCTION_FEATURE=128,
                DIM_EDGE_FEATURE=4, DIM_FC=1024, TYPE="softmax",
                LAYER_NORM=False, ACTIVATION="relu"),
            PARSING_HEAD=namespace(
                USE_RESIDUAL=1, N_DYN_JUNC=300, N_DYN_POSL=300,
                N_DYN_NEGL=40, N_DYN_OTHR=0, N_DYN_OTHR2=300,
                J2L_THRESHOLD=10.0, JMATCH_THRESHOLD=1.5,
                N_OUT_JUNC=250, N_OUT_LINE=2500),
        ),
    )


@lru_cache(maxsize=2)
def load_hawp(device="cpu"):
    """Reject missing or changed weights; never download at inference time."""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError("Run python scripts/prepare_structure_assets.py first")
    if hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("The HAWPv3 checkpoint does not match official provenance")
    from .vendor.hawp_inference.detector import HAWP
    model = HAWP(model_configuration(), gray_scale=True)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def predict_lines(image, *, device="cpu", threshold=0.05):
    """Follow upstream grayscale [0,1], 512-square resize and coordinate export.

    This checkpoint was trained on ImageNet images, not CubiCasa floorplans.
    Its generic lines require semantic filtering before they can become walls.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Line threshold must be in [0,1]")
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    pixels = cv2.resize(gray, (512, 512))
    tensor = torch.from_numpy(pixels.copy()).float()[None, None].to(device) / 255
    model = load_hawp(device)
    started = time.perf_counter()
    with torch.inference_mode():
        result = model(tensor, [{"width": width, "height": height, "filename": ""}])
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    output = result[0] if isinstance(result, tuple) else result
    raw_lines, scores = output.get("lines_pred"), output.get("lines_score")
    lines = []
    if raw_lines is not None and scores is not None:
        for coordinates, score in zip(raw_lines.cpu().numpy(), scores.cpu().numpy()):
            if score >= threshold:
                lines.append({"points": coordinates.reshape(2, 2).astype(float).tolist(),
                              "score": float(score), "source": "HAWPv3"})
    # Upstream overwrites its temporary junction-score variable while matching.
    # Only verified line scores are exposed; no junction confidence is invented.
    return {"lines": lines, "inferenceSeconds": seconds,
            "inputShape": [1, 1, 512, 512],
            "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
            "checkpointSha256": WEIGHTS_SHA256, "threshold": threshold,
            "scope": "Actual pretrained generic line inference; model loading excluded"}
