"""Synthetic metadata fixtures test promotion guards, never neural accuracy.

The 20+20 identities are fabricated contract records without model/image data.
Real inference is exercised separately by the API integration tests.
"""
import hashlib
import json
import pytest
from floorplan_backend import recognition_service as service
from floorplan_backend.download_assets import WEIGHTS_SHA256
from floorplan_backend.evaluate import sha256_file


def write(path,value):
    path.write_text(json.dumps(value),encoding="utf-8",newline="\n")


def fixture_profile(directory,parameters=None):
    parameters={"max_side":768,"wall_alpha":1.,"door_bias":.5} if parameters is None else parameters
    relative="floorplan_backend/recognition_service.py"
    sources={relative:hashlib.sha256((service.ROOT/relative).read_bytes().replace(b"\r\n",b"\n")).hexdigest()}
    samples=[]
    for partition,split in (("development","val"),("holdout","test")):
        for i in range(20):
            name=f"EXPLICIT_SYNTHETIC_{partition}_{i:02d}"
            samples.append({"id":name,"partition":partition,"split":split,"official_folder":name,"image_sha256":hashlib.sha256(name.encode()).hexdigest()})
    dev=[s for s in samples if s["partition"]=="development"];test=[s for s in samples if s["partition"]=="holdout"]
    write(directory/"protocol.json",{"max_side":768,"bias_grid":[0,.25,.5,.75,1],"fixture":"Synthetic contract policy"})
    write(directory/"development_manifest.json",{"samples":dev})
    write(directory/"test_plan.json",{"samples":test})
    hashes=lambda name:sha256_file(directory/name)
    links={"protocolSha256":hashes("protocol.json"),"testPlanSha256":hashes("test_plan.json")}
    write(directory/"development_grid.json",{**links,"partition":"development","imageCount":20,
        "manifestSha256":hashes("development_manifest.json"),"sourceSha256":sources,"checkpointSha256":WEIGHTS_SHA256,
        "selected":{"eligible":True,"profile":parameters},"fixture":"No actual predictions or accuracy results"})
    links["developmentReportSha256"]=hashes("development_grid.json")
    write(directory/"selection.json",{**links,"partition":"development","eligible":True,"profile":parameters,
        "manifestSha256":hashes("development_manifest.json"),"sourceSha256":sources})
    write(directory/"manifest.json",{"selection":{"testPlanSha256":hashes("test_plan.json")},"samples":samples})
    paired={**links,"partition":"holdout","imageCount":20,"promotion":{"eligible":True,"conditions":{key:True for key in service.REQUIRED_CONDITIONS}},
        "profile":parameters,"sourceSha256":sources,"checkpointSha256":WEIGHTS_SHA256,"selectionSha256":hashes("selection.json"),
        "developmentManifestSha256":hashes("development_manifest.json"),"manifestSha256":hashes("manifest.json")}
    write(directory/"paired_test.json",paired)
    profile={**links,"manifestSha256":hashes("manifest.json"),"profile":parameters,"sourceSha256":sources,"checkpointSha256":WEIGHTS_SHA256,
        "selectionSha256":hashes("selection.json"),"pairedReportSha256":hashes("paired_test.json")}
    write(directory/"production_profile.json",profile)
    return profile


def test_missing_or_invalid_profile_falls_back(tmp_path):
    assert service.validated_profile(tmp_path)[0] is None
    (tmp_path/"production_profile.json").write_text("{malformed")
    assert service.validated_profile(tmp_path)[0] is None


def test_closed_profile_is_accepted_without_raw_data_or_model(tmp_path):
    expected=fixture_profile(tmp_path)
    assert service.validated_profile(tmp_path)[0]==expected


@pytest.mark.parametrize("filename",["paired_test.json","selection.json","protocol.json","development_manifest.json","development_grid.json","test_plan.json","manifest.json"])
def test_changed_frozen_record_bytes_reject_profile(tmp_path,filename):
    fixture_profile(tmp_path);path=tmp_path/filename
    path.write_text(path.read_text()+" ")
    assert service.validated_profile(tmp_path)[0] is None


@pytest.mark.parametrize("mutation",["rejected","condition_failed","source_digest","outside_root","profile_mismatch","checkpoint_mismatch","internal_selection_link"])
def test_rehashed_but_internally_invalid_report_never_qualifies(tmp_path,mutation):
    profile=fixture_profile(tmp_path);path=tmp_path/"paired_test.json";paired=json.loads(path.read_text())
    if mutation=="rejected":paired["promotion"]["eligible"]=False
    elif mutation=="condition_failed":paired["promotion"]["conditions"]["DoorPrecision"]=False
    elif mutation=="source_digest":profile["sourceSha256"]={"server.py":"0"*64};paired["sourceSha256"]=profile["sourceSha256"]
    elif mutation=="outside_root":profile["sourceSha256"]={"../outside.py":"0"*64};paired["sourceSha256"]=profile["sourceSha256"]
    elif mutation=="profile_mismatch":profile["profile"]={**profile["profile"],"door_bias":1}
    elif mutation=="checkpoint_mismatch":profile["checkpointSha256"]="changed"
    elif mutation=="internal_selection_link":paired["selectionSha256"]="0"*64
    write(path,paired);profile["pairedReportSha256"]=sha256_file(path)
    write(tmp_path/"production_profile.json",profile)
    assert service.validated_profile(tmp_path)[0] is None


@pytest.mark.parametrize("parameters",[[],None,
    {"max_side":512,"wall_alpha":1,"door_bias":.5},{"max_side":768.,"wall_alpha":1,"door_bias":.5},
    {"max_side":768,"wall_alpha":True,"door_bias":.5},{"max_side":768,"wall_alpha":.1,"door_bias":.5},
    {"max_side":768,"wall_alpha":1,"door_bias":True},{"max_side":768,"wall_alpha":1,"door_bias":-.5},
    {"max_side":768,"wall_alpha":1,"door_bias":float("nan")},{"max_side":768,"wall_alpha":float("inf"),"door_bias":.5}])
def test_unsupported_parameters_fall_back_even_with_closed_hashes(tmp_path,parameters):
    if parameters is None:
        assert not service.valid_parameters(None,{"max_side":768,"bias_grid":[0,.5,1]})
    else:
        fixture_profile(tmp_path,parameters)
        assert service.validated_profile(tmp_path)[0] is None


def test_explicit_baseline_override(monkeypatch):
    import floorplan_backend.inference as inference
    monkeypatch.setenv("FIELDWORK_RECOGNITION_MODE","baseline")
    monkeypatch.setattr(inference,"analyze_floorplan",lambda *args:{"model":{},"sample":{}})
    result=service.analyze_current_floorplan("synthetic-contract-only.png")
    assert result["model"]["recognitionMethod"]=="Baseline semantic decoder"


def test_promoted_profile_uses_actual_decoder_parameters_without_inference(monkeypatch):
    """Explicit stubs verify dispatch; no network/model forward is executed."""
    import floorplan_backend.inference as inference
    import floorplan_backend.rotation_wall as rotation
    monkeypatch.delenv("FIELDWORK_RECOGNITION_MODE",raising=False)
    parameters={"max_side":768,"wall_alpha":1.,"door_bias":.5}
    monkeypatch.setattr(service,"validated_profile",lambda:({"profile":parameters},"Synthetic contract dispatch"))
    calls=[]
    monkeypatch.setattr(rotation,"compute_rotation_evidence",lambda image,side,device:(calls.append((image,side,device)) or {"fixture":"fake evidence"}))
    monkeypatch.setattr(rotation,"decode_rotation",lambda evidence,**values:(calls.append(values) or {"fixture":"fake decoded result"}))
    monkeypatch.setattr(inference,"build_sample",lambda result,**kwargs:{"id":kwargs["sample_id"],
        "imageSize":{"width":20,"height":20},"rooms":[{"id":"room","polygon":[[1,1],[10,10],[1,10],[10,1]]}]})
    monkeypatch.setattr(inference,"model_metadata",lambda:{"fixture":"No real inference"})
    result=service.analyze_current_floorplan("synthetic-contract.png",sample_id="fixture")
    assert calls==[("synthetic-contract.png",768,"cpu"),{"wall_alpha":1.,"door_bias":.5}]
    assert result["model"]["recognitionProfile"]==parameters
    assert result["sample"]["geometryCleanup"]["counts"]["invalidBefore"]==1
    assert result["sample"]["geometryCleanup"]["counts"]["invalidAfter"]==0


def test_size_mismatch_uses_baseline_with_specific_explanation(monkeypatch):
    import floorplan_backend.inference as inference
    monkeypatch.delenv("FIELDWORK_RECOGNITION_MODE",raising=False)
    monkeypatch.setattr(service,"validated_profile",lambda:({"profile":{"max_side":768}},"Profile available"))
    monkeypatch.setattr(inference,"analyze_floorplan",lambda *args:{"model":{},"sample":{}})
    result=service.analyze_current_floorplan("synthetic-contract.png",max_side=512)
    assert result["model"]["recognitionMethod"]=="Baseline semantic decoder"
    assert "requested 512" in result["model"]["recognitionNote"]


def test_refresh_records_exact_artifact_and_annotation_bytes_without_inference(tmp_path,monkeypatch):
    """Package one fabricated 8x8 result; this does not measure recognition."""
    import numpy as np
    from PIL import Image
    import floorplan_backend.build_recognition_demo as demo
    directory=tmp_path/"docs/conservative_improvement"
    directory.mkdir(parents=True)
    (directory/"production_profile.json").write_text("synthetic profile")
    data=tmp_path/"dist/data";data.mkdir(parents=True)
    folder=tmp_path/"floorplan_backend/samples/SYNTHETIC_8X8"
    folder.mkdir(parents=True)
    image=Image.new("RGB",(8,8),(255,255,255));image.save(folder/"F1_scaled.png")
    (folder/"model.svg").write_text("<svg><!-- fabricated fixture, not an official annotation --></svg>")
    old={"model":{"fixture":"Synthetic packaging test"},"samples":[{
        "id":"SYNTHETIC_8X8","name":"Fabricated image","image":"data/fabricated.png",
        "provenance":{"fixture":True},"evaluation":{"roomMeanIoU":None}}]}
    write(data/"floorplans.json",old)
    original_bytes=(data/"floorplans.json").read_bytes()
    (tmp_path/"RoomPlanner.html").write_text("<html>synthetic baseline</html>")
    original_html=(tmp_path/"RoomPlanner.html").read_bytes()
    parameters={"max_side":768,"wall_alpha":1.,"door_bias":.5}
    monkeypatch.setattr(demo,"ROOT",tmp_path);monkeypatch.setattr(demo,"DIRECTORY",directory)
    monkeypatch.setattr(demo,"validated_profile",lambda:({"profile":parameters},"Synthetic packaging test"))
    calls=[]
    monkeypatch.setattr(demo,"compute_rotation_evidence",lambda path,**kwargs:(calls.append(kwargs) or {}))
    zero=np.zeros((8,8),dtype=np.uint8)
    monkeypatch.setattr(demo,"decode_rotation",lambda evidence,**kwargs:{"image":image,"room_mask":zero,"icon_mask":zero})
    monkeypatch.setattr(demo,"build_sample",lambda result,**kwargs:{"id":kwargs["sample_id"],
        "imageSize":{"width":8,"height":8},"rooms":[{"id":"room","polygon":[[1,1],[6,6],[1,6],[6,1]]}]})
    monkeypatch.setattr(demo,"load_ground_truth",lambda *args:(zero,zero))
    demo.main()
    report=json.loads((directory/"demo_refresh.json").read_text());sample=report["samples"][0]
    assert calls==[{"max_side":768}]
    assert sample["geometryCleanup"]["counts"]["invalidBefore"]==1
    assert sample["geometryCleanup"]["counts"]["invalidAfter"]==0
    assert (data/"floorplans_baseline.json").read_bytes()==original_bytes
    assert (tmp_path/"RoomPlannerBaseline.html").read_bytes()==original_html
    for field,name in (("image","F1_scaled.png"),("annotation","model.svg")):
        path=folder/name
        assert sample[field+"Sha256"]==sha256_file(path)
        assert sample[field+"Bytes"]==path.stat().st_size
    for head in ("rooms","icons"):
        artifact=sample["artifacts"][head];path=tmp_path/artifact["path"]
        assert artifact["sha256"]==sha256_file(path)
        assert artifact["bytes"]==path.stat().st_size>0
