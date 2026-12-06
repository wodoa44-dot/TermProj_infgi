"""Use only a frozen, independently evaluated recognition profile.

The historical baseline module remains unchanged and explicitly selectable.
Missing/stale profiles fall back to baseline with an honest method label.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path

from .evaluate import sha256_file

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/"docs/conservative_improvement"
REQUIRED_CONDITIONS=("WallGain","WallPrecision","WallNonTargetBudget","DoorGain","DoorPrecision","DoorNonTargetBudget")


def sources_match(expected):
    """Compare portable LF digests without importing experimental runners."""
    if not isinstance(expected,dict) or not expected:return False
    for relative,digest in expected.items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():return False
        if hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=digest:return False
    return True


def valid_parameters(parameters,protocol):
    """Only the frozen 768-pixel experiment and predeclared numeric grid apply."""
    if not isinstance(parameters,dict) or not isinstance(protocol,dict):return False
    if type(parameters.get("max_side")) is not int or parameters["max_side"]!=768:return False
    if type(protocol.get("max_side")) is not int or protocol["max_side"]!=768:return False
    def numeric(value):
        if not isinstance(value,(int,float)) or isinstance(value,bool):return False
        try:return math.isfinite(value)
        except OverflowError:return False
    alpha,door=parameters.get("wall_alpha"),parameters.get("door_bias")
    grid=protocol.get("bias_grid")
    return numeric(alpha) and alpha in (0,.25,.5,.75,1) and numeric(door) and isinstance(grid,list) and bool(grid) and all(numeric(x) for x in grid) and door in grid


def validate_frozen_records(directory):
    """Close the evidence hash chain without importing a model or raw dataset.

    Raw evaluation images are intentionally unnecessary for deployed inference.
    Production must still ship the frozen small reports/manifests it references.
    """
    from .download_assets import WEIGHTS_SHA256
    directory=Path(directory)
    names=("selection.json","paired_test.json","protocol.json","development_manifest.json","development_grid.json","test_plan.json","manifest.json")
    records={name:json.loads((directory/name).read_text(encoding="utf-8")) for name in names}
    if not all(isinstance(value,dict) for value in records.values()):raise ValueError("Frozen records must be JSON objects")
    hashes={name:sha256_file(directory/name) for name in names}
    selection,paired,protocol=records["selection.json"],records["paired_test.json"],records["protocol.json"]
    development=records["development_grid.json"]
    links={"protocolSha256":"protocol.json","testPlanSha256":"test_plan.json","developmentReportSha256":"development_grid.json"}
    if any(selection[key]!=hashes[name] or paired[key]!=hashes[name] for key,name in links.items()):
        raise ValueError("Frozen policy, plan or development report changed")
    if selection["manifestSha256"]!=hashes["development_manifest.json"] or paired["developmentManifestSha256"]!=hashes["development_manifest.json"] or paired["manifestSha256"]!=hashes["manifest.json"] or paired["selectionSha256"]!=hashes["selection.json"]:
        raise ValueError("Frozen selection or dataset manifest links differ")
    if development["manifestSha256"]!=hashes["development_manifest.json"] or development["protocolSha256"]!=hashes["protocol.json"] or development["testPlanSha256"]!=hashes["test_plan.json"] or records["manifest.json"]["selection"]["testPlanSha256"]!=hashes["test_plan.json"]:
        raise ValueError("Development and acquired test do not share the frozen policy/plan")
    checks=paired["promotion"].get("conditions",{})
    if selection["eligible"] is not True or paired["promotion"]["eligible"] is not True or development["selected"]["eligible"] is not True or any(checks.get(key) is not True for key in REQUIRED_CONDITIONS):
        raise ValueError("The candidate did not pass every declared promotion condition")
    if selection.get("partition")!="development" or development.get("partition")!="development" or paired.get("partition")!="holdout" or development.get("imageCount")!=20 or paired.get("imageCount")!=20:
        raise ValueError("Expected the frozen 20-development/20-unseen-test experiment")
    dev=records["development_manifest.json"]["samples"]
    test=[s for s in records["manifest.json"]["samples"] if s.get("partition")=="holdout"]
    planned=records["test_plan.json"]["samples"]
    identity=lambda sample:(sample["id"],sample["official_folder"])
    if len(dev)!=20 or len(test)!=20 or len(planned)!=20 or any(s.get("partition")!="development" or s.get("split")!="val" for s in dev) or any(s.get("split")!="test" for s in test) or {identity(s) for s in test}!={identity(s) for s in planned}:
        raise ValueError("Runtime records do not describe the planned 20+20 official split members")
    if {s["official_folder"] for s in dev}&{s["official_folder"] for s in test} or {s["image_sha256"] for s in dev}&{s["image_sha256"] for s in test} or len({s["image_sha256"] for s in test})!=20:
        raise ValueError("Runtime test members overlap development or duplicate image bytes")
    parameters=selection["profile"]
    if not valid_parameters(parameters,protocol) or paired["profile"]!=parameters or development["selected"]["profile"]!=parameters:
        raise ValueError("Recognition parameters differ from the tested 768-pixel profile")
    sources=selection["sourceSha256"]
    if paired["sourceSha256"]!=sources or development["sourceSha256"]!=sources or not sources_match(sources):
        raise ValueError("Frozen prediction/selection sources changed")
    if paired["checkpointSha256"]!=WEIGHTS_SHA256 or development["checkpointSha256"]!=WEIGHTS_SHA256:
        raise ValueError("Recognition records do not identify the official unchanged checkpoint")
    reuse=selection.get("developmentReuse")
    if reuse is not None:
        if not isinstance(reuse,dict) or reuse!=development.get("developmentReuse") or reuse!=paired.get("developmentReuse"):
            raise ValueError("Cached development reuse provenance differs")
        parent_path=(ROOT/reuse["reportPath"]).resolve()
        if not parent_path.is_relative_to(ROOT.resolve()) or sha256_file(parent_path)!=reuse["reportSha256"]:
            raise ValueError("The original cached development measurement changed")
        parent=json.loads(parent_path.read_text(encoding="utf-8"))
        if parent.get("partition")!="development" or parent.get("imageCount")!=20 or parent["manifestSha256"]!=reuse["measurementManifestSha256"] or parent["protocolSha256"]!=reuse["measurementProtocolSha256"] or parent["sourceSha256"]!=reuse["measurementSourceSha256"] or not sources_match(parent["sourceSha256"]):
            raise ValueError("Cached metrics no longer refer to their actual development measurement")
    return {"selection":selection,"paired":paired,"protocol":protocol,"hashes":hashes,"records":records}


def validated_profile(directory=DIRECTORY):
    directory=Path(directory);path=directory/"production_profile.json"
    if not path.is_file(): return None,"No promoted recognition profile is available"
    try:
        profile=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(profile,dict):raise ValueError("Production profile must be a JSON object")
        bundle=validate_frozen_records(directory);paired=bundle["paired"];selection=bundle["selection"]
        if profile["pairedReportSha256"]!=bundle["hashes"]["paired_test.json"] or profile["selectionSha256"]!=bundle["hashes"]["selection.json"]:
            raise ValueError("Validation records differ from the promoted profile")
        if profile["profile"]!=selection["profile"] or paired["sourceSha256"]!=profile["sourceSha256"] or profile["checkpointSha256"]!=paired["checkpointSha256"]:
            raise ValueError("Profile is not the validated unchanged-source candidate")
        for key,name in (("protocolSha256","protocol.json"),("manifestSha256","manifest.json"),("developmentReportSha256","development_grid.json"),("testPlanSha256","test_plan.json")):
            if profile[key]!=bundle["hashes"][name]:raise ValueError("Production profile policy/dataset bindings differ")
        return profile,"Development-selected four-view Wall consensus and Door score adjustment; unchanged CNN weights"
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None,"Validated profile is stale or incomplete; baseline decoder retained"


def analyze_current_floorplan(image_path,max_side=768,device="cpu",sample_id="uploaded",image_url=None):
    from .inference import analyze_floorplan
    if os.environ.get("FIELDWORK_RECOGNITION_MODE","validated").lower()=="baseline":
        result=analyze_floorplan(image_path,max_side,device,sample_id,image_url)
        result["model"]["recognitionMethod"]="Baseline semantic decoder"
        return result
    profile,note=validated_profile()
    if profile is None or max_side!=profile["profile"]["max_side"]:
        if profile is not None:note=f"The promoted profile was validated only at 768 pixels; requested {max_side} uses the baseline decoder"
        result=analyze_floorplan(image_path,max_side,device,sample_id,image_url)
        result["model"]["recognitionMethod"]="Baseline semantic decoder"
        result["model"]["recognitionNote"]=note
        return result
    from .rotation_wall import compute_rotation_evidence,decode_rotation
    from .inference import build_sample,model_metadata
    from .geometry_cleanup import cleanup_sample
    offsets=profile["profile"]
    evidence=compute_rotation_evidence(image_path,max_side,device)
    prediction=decode_rotation(evidence,wall_alpha=offsets["wall_alpha"],door_bias=offsets["door_bias"])
    sample=build_sample(prediction,sample_id=sample_id,image_url=image_url)
    sample,_=cleanup_sample(sample)
    result={"model":model_metadata(),"sample":sample}
    result["model"]["recognitionMethod"]="Four-view Wall consensus and development-selected Door score adjustment"
    result["model"]["recognitionProfile"]=offsets
    result["model"]["recognitionNote"]=note
    result["sample"]["geometrySource"]="Official CubiCasa predictions with validated four-view Wall consensus and Door score adjustment"
    result["sample"]["note"]="Four-view Wall consensus and a fixed Door score adjustment are enabled. Review predicted boundaries and supply a measured scale."
    return result
