"""Four-view Wall score averaging while preserving the first recognition study.

The official weights, original resize/normalization and baseline helper remain
unchanged. Three extra tensor orientations predict Wall scores; scores are
inverted into original image pixels before streaming FP32 averaging. No truth
or evaluation result is read here. Development alone must choose the mixing
weight; a new locked test subset must be used for the next comparison.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import refine_inference as R

WALL_ALPHAS=(0.,.25,.5,.75,1.)
METHOD="Wall-only four-quarter-turn score averaging with baseline non-Wall redistribution"


def invert_wall_view(scores,quarter_turns,original_shape):
    """Map a rotated HxW probability image back without interpolation."""
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.dtype!=np.dtype("float32") or not np.all(np.isfinite(scores)):
        raise ValueError("Wall view must be a finite two-dimensional FP32 score map")
    if quarter_turns not in (0,1,2,3):
        raise ValueError("Only the four quarter-turn orientations are supported")
    if np.any(scores<0) or np.any(scores>1):
        raise ValueError("Wall view scores must lie in [0,1]")
    restored=np.rot90(scores,k=-quarter_turns).copy()
    if restored.shape!=tuple(original_shape):
        raise ValueError("Inverted Wall view does not match the original image shape")
    return restored


def rotation_binding(baseline_binding):
    source=Path(__file__).resolve()
    key="floorplan_backend/rotation_wall.py"
    hashes={**baseline_binding.get("sourceSha256",{}),key:R.file_hash(source,True)}
    return {"method":METHOD,"quarterTurns":[0,1,2,3],"degrees":[0,90,180,270],
        "sourceHashFormat":R.SOURCE_HASH_FORMAT,"sourceSha256":hashes,
        "imageSha256":baseline_binding.get("imageSha256"),"imageSize":baseline_binding["imageSize"],
        "maxInputSide":baseline_binding["maxInputSide"],"checkpointSha256":baseline_binding.get("checkpointSha256"),
        "device":baseline_binding["device"],"threads":baseline_binding.get("threads"),
        "precision":"Streaming FP32 Wall probability sum/mean; no quantization",
        "normalization":"Same RGB EXIF correction, Pillow bilinear resize and [-1,1] tensor as the baseline, then torch.rot90 on the resized tensor",
        "inversion":"Bilinear logits at each rotated original resolution; Wall softmax score followed by exact inverse quarter-turn",
        "interpretation":"Averaged model scores, not empirically calibrated probabilities or physical-safety confidence"}


def compute_rotation_evidence(image_path,max_side=768,device="cpu"):
    """One original forward plus three rotations; retain only one image's maps."""
    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from .inference import load_model
    started=time.perf_counter()
    evidence=R.compute_evidence(image_path,max_side=max_side,device=device)
    image=evidence["image"];width,height=image.size
    original_shape=(height,width)
    input_size=evidence["inference"]["inputSize"]
    resized=image.resize((input_size["width"],input_size["height"]),Image.Resampling.BILINEAR)
    pixels=np.array(resized,dtype=np.float32)
    tensor=torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0)
    tensor=(2.0*tensor/255.0-1.0).to(device)
    model=load_model(device=device)
    if torch.get_num_threads()!=evidence["binding"]["threads"]:
        raise ValueError("Rotation inference must retain the baseline CPU thread count")
    total=evidence["wall_target_probability"].copy()
    timings=[{"quarterTurns":0,"degrees":0,"inputSize":dict(input_size),"originalOutputSize":{"width":width,"height":height},
        "seconds":evidence["inference"]["inferenceSeconds"],
        "scope":"Original baseline network and both semantic heads; evidence extraction and binding verification are separate."}]
    for turns in (1,2,3):
        view_started=time.perf_counter()
        rotated=torch.rot90(tensor,k=turns,dims=(-2,-1)).contiguous()
        view_height,view_width=(width,height) if turns%2 else (height,width)
        with torch.inference_mode():
            prediction=model(rotated)
            room_logits=functional.interpolate(prediction[:,21:33],size=(view_height,view_width),mode="bilinear",align_corners=False)
            wall=room_logits.softmax(dim=1)[0,2].cpu().numpy().astype(np.float32,copy=True)
        restored=invert_wall_view(wall,turns,original_shape)
        np.add(total,restored,out=total)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        timings.append({"quarterTurns":turns,"degrees":turns*90,
            "inputSize":{"width":int(rotated.shape[-1]),"height":int(rotated.shape[-2])},
            "originalOutputSize":{"width":view_width,"height":view_height},
            "seconds":round(time.perf_counter()-view_started,6),
            "scope":"Additional rotated network, room logits to rotated original pixels, Wall softmax, inverse rotation and transfer; no icon decode or SVG parsing."})
        del rotated,prediction,room_logits,wall,restored
    np.divide(total,np.float32(4),out=total)
    if total.shape!=original_shape or not np.all(np.isfinite(total)) or np.any(total<0) or np.any(total>1):
        raise ValueError("Four-view Wall scores are invalid")
    original_binding=evidence["binding"]
    provenance=rotation_binding(original_binding)
    evidence["rotation_baseline_binding"]=original_binding
    evidence["rotation_binding"]=provenance
    evidence["binding"]={**original_binding,"sourceSha256":provenance["sourceSha256"],"wallRotationMethod":METHOD}
    evidence["wall_ensemble_probability"]=total
    evidence["rotation_view_timings"]=timings
    evidence["inference"]={**evidence["inference"],"wallRotation":{"method":METHOD,"viewCount":4,
        "additionalViewsSeconds":round(sum(v["seconds"] for v in timings[1:]),6),
        "wholeEvidenceSeconds":round(time.perf_counter()-started,6),"viewTimings":timings,
        "wholeEvidenceScope":"Original evidence generation including binding verification and three extra view forwards; excludes annotation, scoring, decoding choices and report export."}}
    return evidence


def decode_rotation(evidence,wall_alpha=0,door_bias=1):
    """Mix Wall scores; preserve the baseline distribution among other labels.

    At alpha=0 the original Wall mask/confidence are returned byte for byte.
    Other alpha values redistribute total non-Wall score using its unchanged
    relative exponential mass. This is not a new softmax-trained network.
    """
    try:
        alpha=float(wall_alpha)
    except (TypeError,ValueError,OverflowError) as error:
        raise ValueError("wall_alpha must be one of0,0.25,0.5,0.75,1") from error
    if not math.isfinite(alpha) or alpha not in WALL_ALPHAS:
        raise ValueError("wall_alpha must be one of0,0.25,0.5,0.75,1")
    result=R.decode_evidence(evidence,wall_bias=0,door_bias=door_bias)
    ensemble=np.asarray(evidence.get("wall_ensemble_probability"))
    original=evidence["wall_target_probability"]
    if ensemble.shape!=original.shape or ensemble.dtype!=np.dtype("float32") or not np.all(np.isfinite(ensemble)) or np.any(ensemble<0) or np.any(ensemble>1):
        raise ValueError("Wall ensemble requires finite original-size FP32 scores in [0,1]")
    if alpha!=0:
        score=(np.float32(1-alpha)*original+np.float32(alpha)*ensemble).astype(np.float32)
        other=((np.float32(1)-score)/evidence["wall_other_exp_sum"]).astype(np.float32)
        labels=evidence["wall_other_labels"]
        choose=(score>other)|((score==other)&(R.TARGET_INDEX<labels))
        result["room_mask"]=np.where(choose,R.TARGET_INDEX,labels).astype(np.uint8)
        result["room_confidence"]=np.where(choose,score,other).astype(np.float32)
    result["inference"]["wallRotationSelection"]={"method":METHOD,"wallAlpha":alpha,"doorBias":float(door_bias),
        "baselineWallExactWhenAlphaZero":True,
        "confidenceNote":"Wall-only averaged scores with baseline non-Wall redistribution; not empirically calibrated reliability or a physical-safety guarantee."}
    return result
