"""Known arithmetic and explicit contract mocks, not model measurements."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from floorplan_backend.evaluate import (aggregate_confusions, bootstrap_intervals,
    confusion_matrix_checked, evaluate, load_manifest, load_selection,
    memory_snapshot, metrics_from_confusion, sha256_file)


def write_json(path,value):
    path.write_text(json.dumps(value,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def test_known_confusion_orientation_and_metrics():
    truth=np.array([[0,0,1],[1,2,2]])
    predicted=np.array([[0,1,0],[1,2,1]])
    assert confusion_matrix_checked(truth,predicted,3).tolist()==[[1,1,0],[1,1,0],[0,1,1]]
    result=metrics_from_confusion([[8,2,0],[1,3,1],[0,2,3]],["Background","Room","Door"])
    assert result["pixelAccuracy"]==.7
    assert result["classIoU"]=={"Background":.727273,"Room":.333333,"Door":.5}
    assert result["classPrecision"]=={"Background":.888889,"Room":.428571,"Door":.75}
    assert result["classRecall"]=={"Background":.8,"Room":.6,"Door":.6}
    assert result["classSupportPixels"]=={"Background":10,"Room":5,"Door":5}
    assert result["classPredictedPixels"]=={"Background":9,"Room":7,"Door":4}
    assert result["meanIoU"]==.520202
    assert result["meanIoUExcludingBackground"]==.416667


def test_absent_and_predicted_only_class_denominators_are_explicit():
    result=metrics_from_confusion([[3,2,0,0],[0,0,0,0],[1,0,0,0],[0,0,0,0]],["Background","Predicted only","Truth only","Absent"])
    assert result["classIoU"]=={"Background":.5,"Predicted only":0.,"Truth only":0.,"Absent":None}
    assert result["classPrecision"]["Predicted only"]==0
    assert result["classRecall"]["Predicted only"] is None
    assert result["classPrecision"]["Truth only"] is None
    assert result["classRecall"]["Truth only"]==0
    assert result["classesInMean"]==3
    assert result["macroPrecision"]==.375
    assert result["macroRecall"]==.3
    empty=metrics_from_confusion(np.zeros((2,2),dtype=int),["Background","Room"])
    for key in ["meanIoU","meanIoUExcludingBackground","pixelAccuracy","macroPrecision","macroRecall"]:
        assert empty[key] is None
    json.dumps(empty,allow_nan=False)


def test_aggregate_sums_pixels_instead_of_averaging_image_scores():
    first=np.array([[1000,0],[0,0]]);second=np.array([[0,0],[1,0]])
    result=aggregate_confusions([first,second],["Background","Room"])
    assert result["confusionMatrix"]==[[1000,0],[1,0]]
    assert result["pixelAccuracy"]==.999001
    assert result["pixelAccuracy"]!=.5


@pytest.mark.parametrize("truth,predicted,classes",[
    ([[0,1]],[[0]],2),([0,1],[0,1],2),([[0]],[[2]],2),([[0]],[[-1]],2),
    ([[0]],[[float("nan")]],2),([[0]],[[.2]],2),([[.5]],[[0]],2),([[0]],[[0]],0)])
def test_invalid_label_maps_fail_instead_of_silent_miscount(truth,predicted,classes):
    with pytest.raises(ValueError):confusion_matrix_checked(truth,predicted,classes)


def test_invalid_ground_truth_pixels_are_ignored_but_predictions_still_validated():
    assert confusion_matrix_checked([[-1,0,255]],[[0,1,1]],2).tolist()==[[0,1],[0,0]]
    with pytest.raises(ValueError):confusion_matrix_checked([[-1]],[[9]],2)


@pytest.mark.parametrize("matrix",[[[1,-1],[0,0]],[[1,.5],[0,1]],[[1,float("inf")],[0,0]],[[1,0,0],[0,0,0]]])
def test_invalid_confusion_matrices_fail(matrix):
    with pytest.raises(ValueError):metrics_from_confusion(matrix,["Background","Room"])


def test_bootstrap_is_seeded_and_resamples_images():
    matrices=[np.array([[8,1],[1,2]]),np.array([[3,2],[0,5]])]
    first=bootstrap_intervals(matrices,["Background","Room"],repetitions=50,seed=17)
    assert first==bootstrap_intervals(matrices,["Background","Room"],repetitions=50,seed=17)
    assert first["imageCount"]==2
    assert "convenience subset" in first["scope"]
    for interval in first["intervals"].values():
        assert 0<=interval["lower"]<=interval["upper"]<=1
    one=bootstrap_intervals([matrices[0]],["Background","Room"],repetitions=10,seed=3)
    assert one["intervals"]["meanIoU"]["lower"]==one["intervals"]["meanIoU"]["upper"]
    assert not bootstrap_intervals(matrices,["Background","Room"],repetitions=0)["enabled"]
    json.dumps(first,allow_nan=False)


@pytest.fixture
def manifest_files(tmp_path):
    records=[]
    for role,split in [("development","val"),("holdout","test")]:
        image=tmp_path/f"{role}.png";image.write_bytes(f"MOCK {role} image bytes, not a real image".encode())
        annotation=tmp_path/f"{role}.svg";annotation.write_bytes(f"MOCK {role} SVG".encode())
        records.append({"id":f"{role}_01","partition":role,"split":split,"official_folder":f"mock/{role}",
            "image":image.name,"annotation":annotation.name,"image_sha256":sha256_file(image),"annotation_sha256":sha256_file(annotation)})
    path=tmp_path/"manifest.json"
    write_json(path,{"schemaVersion":1,"dataset":{"name":"Explicit test fixture, not real CubiCasa data"},"selection":{"kind":"test fixture"},"samples":records})
    return path,tmp_path


def test_manifest_verifies_files_and_rejects_tampering(manifest_files):
    path,root=manifest_files
    _,records=load_manifest(path,root,"development")
    assert len(records)==1 and records[0]["split"]=="val"
    (root/records[0]["image"]).write_bytes(b"modified")
    with pytest.raises(ValueError,match="Checksum mismatch"):load_manifest(path,root,"development")


@pytest.mark.parametrize("mutation",["cross_split","demo_overlap","same_folder","escape"])
def test_manifest_rejects_protocol_leakage(manifest_files,mutation):
    path,root=manifest_files;manifest=json.loads(path.read_text())
    if mutation=="cross_split":manifest["samples"][0]["split"]="test"
    if mutation=="demo_overlap":manifest["samples"][1]["official_folder"]="high_quality_architectural/1191"
    if mutation=="same_folder":manifest["samples"][1]["official_folder"]=manifest["samples"][0]["official_folder"]
    if mutation=="escape":manifest["samples"][0]["image"]="../outside.png"
    write_json(path,manifest)
    with pytest.raises(ValueError):load_manifest(path,root,"development")


def test_holdout_requires_hashed_development_selection(manifest_files,tmp_path):
    path,root=manifest_files;manifest_hash=sha256_file(path)
    report=tmp_path/"development.json";write_json(report,{"partition":"development","manifestSha256":manifest_hash,"maxInputSide":768})
    selection=tmp_path/"selection.json"
    payload={"partition":"development","selected_max_side":768,"rationale":"Explicit mocked protocol test",
        "development_reports":[{"path":report.name,"sha256":sha256_file(report)}]}
    write_json(selection,payload)
    assert load_selection(selection,manifest_hash)["selected_max_side"]==768
    payload["selected_max_side"]=1024;write_json(selection,payload)
    with pytest.raises(ValueError,match="not evaluated"):load_selection(selection,manifest_hash)
    with pytest.raises(ValueError,match="finalized"):evaluate(path,root,"holdout",tmp_path/"never-written.json")
    assert not (tmp_path/"never-written.json").exists()


def test_runner_contract_with_explicit_mock_prediction_not_real_model(manifest_files,tmp_path,monkeypatch):
    """This fixture checks orchestration/artifact output, never actual inference."""
    from PIL import Image
    import floorplan_backend.evaluate as runner
    import floorplan_backend.inference as inference
    import floorplan_backend.download_assets as downloads
    path,root=manifest_files
    weights=tmp_path/"mock-checkpoint.bin";weights.write_bytes(b"MOCK CHECKPOINT")
    monkeypatch.setattr(inference,"WEIGHTS_PATH",weights)
    monkeypatch.setattr(downloads,"WEIGHTS_SHA256",sha256_file(weights))
    calls=[]
    def mock_predict(image,max_side,device):
        calls.append((Path(image).name,max_side,device))
        return {"image":Image.new("RGB",(8,8),"white"),"room_mask":np.zeros((8,8),dtype=np.uint8),"icon_mask":np.zeros((8,8),dtype=np.uint8),
            "inference":{"inferenceSeconds":.01,"modelLoadSeconds":0.,"device":device,"mock":True}}
    monkeypatch.setattr(inference,"predict_masks",mock_predict)
    monkeypatch.setattr(runner,"load_ground_truth",lambda annotation,height,width:(np.zeros((height,width),dtype=np.uint8),np.zeros((height,width),dtype=np.uint8)))
    output=tmp_path/"report.json"
    report=evaluate(path,root,"development",output,max_side=768,artifact_dir=tmp_path/"artifacts",bootstrap=10,seed=8)
    assert calls==[("development.png",768,"cpu")]
    assert report["imageCount"]==1 and report["aggregate"]["rooms"]["pixelAccuracy"]==1
    assert report["samples"][0]["runtime"]["mock"] is True
    assert len(report["samples"][0]["artifacts"])==5
    assert all(Path(p).exists() for p in report["samples"][0]["artifacts"].values())
    assert b"\r\n" not in output.read_bytes(),"Tracked JSON hashes require explicit LF bytes"
    assert json.loads(output.read_text())["manifestSha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
    assert memory_snapshot()["scope"].startswith("Process-wide")
