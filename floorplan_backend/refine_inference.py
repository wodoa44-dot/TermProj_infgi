"""Unchanged-weight Wall/Door logit calibration with reusable FP32 evidence.

Only development data may choose the two biases. Zero bias returns the exact
original softmax/max masks, including FP32 probability ties. Nonzero bias is
added to class2's FP32 logit before comparison with the unchanged other classes.
Evidence caches contain no ground truth and are bound to image/checkpoint,
normalized source hashes, input size, environment and execution device.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
SOURCE_HASH_FORMAT = "sha256 of source bytes with CRLF normalized to LF"
TARGET_INDEX = 2
HEADS = {"wall": ("room",12), "door": ("icon",11)}


@lru_cache(maxsize=32)
def _file_hash(path, size, mtime_ns, canonical_lf=False):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        if canonical_lf:
            digest.update(stream.read().replace(b"\r\n",b"\n"))
        else:
            for block in iter(lambda:stream.read(1024*1024),b""):
                digest.update(block)
    return digest.hexdigest()


def file_hash(path,canonical_lf=False):
    path=Path(path).resolve(); stat=path.stat()
    return _file_hash(str(path),stat.st_size,stat.st_mtime_ns,canonical_lf)


def cache_binding(image_path,max_side=768,device="cpu"):
    """Record prediction inputs only. Never inspect annotation files here."""
    from PIL import Image,ImageOps
    from . import inference
    from .download_assets import WEIGHTS_SHA256,COMMIT
    if not isinstance(max_side,int) or isinstance(max_side,bool) or not 128<=max_side<=2048:
        raise ValueError("max_side must be an integer between128 and2048")
    checkpoint=file_hash(inference.WEIGHTS_PATH)
    if checkpoint!=WEIGHTS_SHA256:
        raise ValueError("Refinement requires the unchanged official checkpoint")
    with Image.open(image_path) as source:
        image=ImageOps.exif_transpose(source)
        size={"width":image.width,"height":image.height}
    sources=[Path(__file__),Path(inference.__file__),
             inference.VENDOR_ROOT/"floortrans/models/hg_furukawa_original.py",
             inference.VENDOR_ROOT/"floortrans/models/model_1427.py"]
    versions={name:importlib.metadata.version(name) for name in ["torch","numpy","Pillow"]}
    return {"schemaVersion":SCHEMA_VERSION,"method":"target-logit-bias-v1","imageSha256":file_hash(image_path),
        "imageSize":size,"maxInputSide":max_side,"device":str(device),"threads":max(1,min(4,os.cpu_count() or 1)),
        "checkpointSha256":checkpoint,"upstreamCommit":COMMIT,"sourceHashFormat":SOURCE_HASH_FORMAT,
        "sourceSha256":{str(path.relative_to(inference.ROOT.parent)).replace("\\","/"):file_hash(path,True) for path in sources},
        "environment":versions,"normalization":"RGB EXIF-corrected; float32 pixels*2/255-1",
        "resize":"Pillow bilinear longest-side bound; original logits bilinear align_corners=False",
        "targetIndices":{"Wall":2,"Door":2},"precision":"FP32 logits, margins and probabilities; no FP16 cache quantization"}


def head_evidence(logits,target_index=2,probability=None,baseline_mask=None,baseline_confidence=None):
    """Compact a finite [classes,height,width] FP32 logit tensor.

    Public for known-logit tests. Exact non-target argmax uses the lower class
    index on ties. The original softmax winner is retained separately because
    FP32 softmax can collapse a tiny logit difference into a probability tie.
    """
    import torch
    tensor=logits.detach() if isinstance(logits,torch.Tensor) else torch.as_tensor(np.asarray(logits))
    if tensor.ndim!=3 or not 0<target_index<tensor.shape[0]-1:
        raise ValueError("Expected [classes,height,width] logits and an interior target index")
    tensor=tensor.to(dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("Logits must be finite")
    with torch.inference_mode():
        probability=tensor.softmax(dim=0) if probability is None else probability
        if baseline_mask is None or baseline_confidence is None:
            baseline_confidence,baseline_mask=probability.max(dim=0)
        left,left_label=tensor[:target_index].max(dim=0)
        right,right_label=tensor[target_index+1:].max(dim=0)
        right_label=right_label+target_index+1
        use_left=left>=right
        other_logits=torch.where(use_left,left,right)
        other_labels=torch.where(use_left,left_label,right_label)
        other_probability=probability.gather(0,other_labels.unsqueeze(0)).squeeze(0)
        # Store the sum of exp(other_logit-best_other_logit), rather than an
        # absolute logsumexp, to remain stable even for very large equal logits.
        other_exp_sum=torch.zeros_like(other_logits)
        for index in range(tensor.shape[0]):
            if index!=target_index:
                other_exp_sum+=(tensor[index]-other_logits).exp()
        as_float=lambda value:value.cpu().numpy().astype(np.float32,copy=True)
        as_label=lambda value:value.cpu().numpy().astype(np.uint8,copy=True)
        return {"margin":as_float(tensor[target_index]-other_logits),"target_logits":as_float(tensor[target_index]),
            "other_logits":as_float(other_logits),"other_labels":as_label(other_labels),"other_exp_sum":as_float(other_exp_sum),
            "target_probability":as_float(probability[target_index]),"other_probability":as_float(other_probability),
            "baseline_mask":as_label(baseline_mask),"baseline_confidence":as_float(baseline_confidence)}


def compute_evidence(image_path,max_side=768,device="cpu"):
    """Run the exact preserved preprocessing/model/softmax path once per image."""
    from PIL import Image,ImageOps
    import torch
    import torch.nn.functional as functional
    from .inference import load_model
    binding=cache_binding(image_path,max_side,device)
    with Image.open(image_path) as source:
        image=ImageOps.exif_transpose(source).convert("RGB")
    width,height=image.size
    ratio=min(1.0,float(max_side)/max(width,height))
    resized_width=max(64,int(round(width*ratio)));resized_height=max(64,int(round(height*ratio)))
    resized=image.resize((resized_width,resized_height),Image.Resampling.BILINEAR)
    pixels=np.array(resized,dtype=np.float32)
    tensor=torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0)
    tensor=(2.0*tensor/255.0-1.0).to(device)
    load_started=time.perf_counter(); model=load_model(device=device);load_seconds=time.perf_counter()-load_started
    if torch.get_num_threads()!=binding["threads"]:
        raise ValueError("Torch thread count differs from the fixed baseline condition")
    started=time.perf_counter()
    with torch.inference_mode():
        prediction=model(tensor)
        room_logits=functional.interpolate(prediction[:,21:33],size=(height,width),mode="bilinear",align_corners=False)
        icon_logits=functional.interpolate(prediction[:,33:44],size=(height,width),mode="bilinear",align_corners=False)
        room_probability=room_logits.softmax(dim=1);icon_probability=icon_logits.softmax(dim=1)
        room_confidence,room_mask=room_probability.max(dim=1)
        icon_confidence,icon_mask=icon_probability.max(dim=1)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    inference_seconds=time.perf_counter()-started
    extraction_started=time.perf_counter()
    wall=head_evidence(room_logits[0],probability=room_probability[0],baseline_mask=room_mask[0],baseline_confidence=room_confidence[0])
    del room_logits,room_probability,room_confidence,room_mask
    door=head_evidence(icon_logits[0],probability=icon_probability[0],baseline_mask=icon_mask[0],baseline_confidence=icon_confidence[0])
    result={"image":image,"binding":binding,"inference":{"device":str(device),"torchVersion":torch.__version__,
        "threads":torch.get_num_threads(),"inputSize":{"width":resized_width,"height":resized_height},
        "outputSize":{"width":width,"height":height},"modelLoadSeconds":round(load_seconds,3),
        "inferenceSeconds":round(inference_seconds,3),"testTimeAugmentation":False,
        "evidenceExtractionSeconds":round(time.perf_counter()-extraction_started,6),
        "scope":"inferenceSeconds matches original network/semantic decode scope. Evidence extraction and image/checkpoint/source verification are separate."}}
    for prefix,head in [("wall",wall),("door",door)]:
        group=HEADS[prefix][0]
        for key,value in head.items():
            result[f"{group}_{key}" if key.startswith("baseline_") else f"{prefix}_{key}"]=value
    validate_evidence(result)
    return result


def _array_keys():
    keys=[]
    for prefix,(group,_) in HEADS.items():
        keys.extend(f"{prefix}_{suffix}" for suffix in ["margin","target_logits","other_logits","other_labels","other_exp_sum","target_probability","other_probability"])
        keys.extend([f"{group}_baseline_mask",f"{group}_baseline_confidence"])
    return keys


def validate_evidence(evidence):
    binding=evidence.get("binding",{})
    if binding.get("schemaVersion")!=SCHEMA_VERSION:
        raise ValueError("Unsupported evidence cache schema")
    size=binding.get("imageSize",{});shape=(size.get("height"),size.get("width"))
    if not all(isinstance(x,int) and x>0 for x in shape):
        raise ValueError("Evidence requires positive original image dimensions")
    for key in _array_keys():
        if key not in evidence:
            raise ValueError(f"Evidence is missing {key}")
        array=np.asarray(evidence[key]);label=key.endswith(("_labels","_mask"))
        if array.shape!=shape or array.dtype!=(np.dtype("uint8") if label else np.dtype("float32")):
            raise ValueError(f"Evidence {key} has the wrong original shape or precision")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Evidence {key} must be finite")
    for prefix,(group,classes) in HEADS.items():
        labels=evidence[f"{prefix}_other_labels"]
        if np.any(labels>=classes) or np.any(labels==TARGET_INDEX) or np.any(evidence[f"{group}_baseline_mask"]>=classes):
            raise ValueError("Evidence contains invalid target/non-target labels")
        for key in [f"{prefix}_target_probability",f"{prefix}_other_probability",f"{group}_baseline_confidence"]:
            if np.any(evidence[key]<0) or np.any(evidence[key]>1):
                raise ValueError("Evidence probability/confidence must lie in [0,1]")
        mass=evidence[f"{prefix}_other_exp_sum"]
        if np.any(mass<1-1e-5) or np.any(mass>classes-1+1e-4):
            raise ValueError("Evidence non-target exponential mass is invalid")


def decode_evidence(evidence,wall_bias=0,door_bias=0):
    """Apply target-only FP32 offsets and return the standard prediction shape."""
    validate_evidence(evidence)
    result={"image":evidence.get("image"),"inference":dict(evidence.get("inference",{}))}
    biases={"wall":wall_bias,"door":door_bias}
    for prefix,(group,_) in HEADS.items():
        try:
            value=float(biases[prefix])
        except (TypeError,ValueError,OverflowError) as error:
            raise ValueError("Calibration biases must be finite scalars") from error
        if not math.isfinite(value) or abs(value)>float(np.finfo(np.float32).max):
            raise ValueError("Calibration biases must be finite FP32 scalars")
        if value==0:
            result[f"{group}_mask"]=evidence[f"{group}_baseline_mask"].copy()
            result[f"{group}_confidence"]=evidence[f"{group}_baseline_confidence"].copy()
            continue
        with np.errstate(over="ignore",invalid="ignore"):
            biased=(evidence[f"{prefix}_target_logits"]+np.float32(value)).astype(np.float32)
        if not np.all(np.isfinite(biased)):
            raise ValueError("Calibration bias produced a non-finite target logit")
        other=evidence[f"{prefix}_other_logits"];labels=evidence[f"{prefix}_other_labels"]
        choose=(biased>other)|((biased==other)&(TARGET_INDEX<labels))
        result[f"{group}_mask"]=np.where(choose,TARGET_INDEX,labels).astype(np.uint8)
        # Numerically stable recalculated softmax, including other classes.
        delta=biased.astype(np.float64)-other.astype(np.float64)
        denominator=np.logaddexp(delta,np.log(evidence[f"{prefix}_other_exp_sum"].astype(np.float64)))
        target_probability=np.exp(delta-denominator)
        other_probability=np.exp(-denominator)
        result[f"{group}_confidence"]=np.where(choose,target_probability,other_probability).astype(np.float32)
    result["inference"]["calibration"]={"wallBias":float(wall_bias),"doorBias":float(door_bias),
        "method":"Add a constant to Wall/room-class2 and Door/icon-class2 logits; unchanged weights and other class logits",
        "confidenceNote":"Recalculated softmax values, not calibrated reliability or physical-safety probabilities"}
    return result


def save_evidence(evidence,cache_path):
    """Write only compact numeric arrays and JSON; no pickle, images or truth."""
    validate_evidence(evidence)
    cache_path=Path(cache_path);cache_path.parent.mkdir(parents=True,exist_ok=True)
    arrays={key:evidence[key] for key in _array_keys()}
    arrays["metadata_json"]=np.array(json.dumps(evidence["binding"],allow_nan=False,separators=(",",":")))
    arrays["runtime_json"]=np.array(json.dumps(evidence.get("inference",{}),allow_nan=False,separators=(",",":")))
    temporary=cache_path.with_name(cache_path.name+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    temporary.replace(cache_path)


def load_evidence(cache_path,image_path,max_side=768,device="cpu"):
    """Reject stale/mismatched caches instead of silently treating them as live."""
    from PIL import Image,ImageOps
    expected=cache_binding(image_path,max_side,device)
    with np.load(cache_path,allow_pickle=False) as archive:
        metadata=json.loads(str(archive["metadata_json"].item()))
        if metadata!=expected:
            raise ValueError("Evidence cache binding differs from the image, model, source, environment or inference setting")
        evidence={key:archive[key].copy() for key in _array_keys()}
        evidence["binding"]=metadata;evidence["inference"]=json.loads(str(archive["runtime_json"].item()))
    with Image.open(image_path) as source:
        evidence["image"]=ImageOps.exif_transpose(source).convert("RGB")
    validate_evidence(evidence)
    return evidence


def analyze_refined_floorplan(image_path,max_side=768,device="cpu",sample_id="uploaded",image_url=None,*,wall_bias=0,door_bias=0):
    """Optional live wrapper; the original baseline inference module is intact."""
    from .inference import build_sample,model_metadata
    evidence=compute_evidence(image_path,max_side,device)
    result=decode_evidence(evidence,wall_bias,door_bias)
    metadata=model_metadata()
    metadata["calibration"]=result["inference"]["calibration"]
    return {"model":metadata,"sample":build_sample(result,sample_id=sample_id,image_url=image_url)}
