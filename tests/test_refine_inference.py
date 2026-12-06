"""Known-logit calibration/cache checks and one explicitly gated real sample."""
from __future__ import annotations
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from floorplan_backend import refine_inference as R


def known_logits(classes):
    logits=torch.full((classes,1,6),-100.,dtype=torch.float32)
    logits[0,0,0]=0;logits[2,0,0]=0
    logits[3,0,1]=0;logits[2,0,1]=0
    logits[1,0,2]=.2;logits[2,0,2]=.1
    logits[5,0,3]=.1;logits[2,0,3]=.4
    logits[3,0,4]=.7;logits[7,0,4]=.5;logits[2,0,4]=1
    logits[1,0,5]=0;logits[2,0,5]=1e-8
    return logits


def make_evidence(room=None,icon=None):
    room=known_logits(12) if room is None else room
    icon=known_logits(11) if icon is None else icon
    height,width=room.shape[1:]
    evidence={"image":Image.new("RGB",(width,height),"white"),
        "binding":{"schemaVersion":1,"imageSize":{"width":width,"height":height},"maxInputSide":768,"device":"cpu","checkpointSha256":"mock-checkpoint","sourceSha256":{"mock.py":"mock-source"}},
        "inference":{"fixture":"Known logits; not real model output"}}
    for prefix,group,logits in [("wall","room",room),("door","icon",icon)]:
        for key,value in R.head_evidence(logits).items():
            evidence[f"{group}_{key}" if key.startswith("baseline_") else f"{prefix}_{key}"]=value
    return evidence


def test_zero_bias_preserves_original_softmax_ties_and_tiny_margin():
    evidence=make_evidence();decoded=R.decode_evidence(evidence)
    for group,classes in [("room",12),("icon",11)]:
        probabilities=known_logits(classes).softmax(dim=0)
        expected_confidence,expected_mask=probabilities.max(dim=0)
        assert np.array_equal(decoded[f"{group}_mask"],expected_mask.numpy())
        assert np.array_equal(decoded[f"{group}_confidence"],expected_confidence.numpy())
        assert decoded[f"{group}_mask"].tolist()==[[0,2,1,2,2,1]]
    assert evidence["wall_margin"][0,5]>0
    assert known_logits(12).argmax(dim=0)[0,5].item()==2
    assert decoded["room_mask"][0,5]==1,"FP32 softmax collapses1e-8 into a probability tie; preserve the original winner"


@pytest.mark.parametrize("bias",[-1.,-.5,.5,1.,1.5,2.])
def test_target_bias_matches_direct_fp32_logit_argmax_and_recalculated_softmax(bias):
    decoded=R.decode_evidence(make_evidence(),wall_bias=bias,door_bias=bias)
    for group,classes in [("room",12),("icon",11)]:
        logits=known_logits(classes);logits[2]+=bias
        expected=logits.argmax(dim=0)
        expected_confidence=logits.softmax(dim=0).gather(0,expected.unsqueeze(0)).squeeze(0)
        assert np.array_equal(decoded[f"{group}_mask"],expected.numpy())
        np.testing.assert_allclose(decoded[f"{group}_confidence"],expected_confidence.numpy(),rtol=2e-6,atol=1e-7)


def test_wall_and_door_offsets_are_independent():
    evidence=make_evidence();decoded=R.decode_evidence(evidence,wall_bias=2,door_bias=0)
    assert np.array_equal(decoded["icon_mask"],evidence["icon_baseline_mask"])
    assert not np.array_equal(decoded["room_mask"],evidence["room_baseline_mask"])


def test_fp32_logit_addition_not_subtracted_margin_controls_extreme_ties():
    room=torch.full((12,1,1),1e8);icon=torch.full((11,1,1),1e8)
    evidence=make_evidence(room,icon)
    decoded=R.decode_evidence(evidence,.5,.5)
    assert decoded["room_mask"].item()==0,"FP32 addition rounds away a0.5 offset at1e8"
    assert decoded["icon_mask"].item()==0
    np.testing.assert_allclose(decoded["room_confidence"],1/12,rtol=1e-6)
    np.testing.assert_allclose(decoded["icon_confidence"],1/11,rtol=1e-6)


@pytest.mark.parametrize("value",[float("nan"),float("inf"),float("-inf"),1e100])
def test_nonfinite_or_unrepresentable_bias_is_rejected(value):
    with pytest.raises(ValueError,match="finite"):R.decode_evidence(make_evidence(),wall_bias=value)
    with pytest.raises(ValueError,match="finite"):R.decode_evidence(make_evidence(),door_bias=value)


@pytest.mark.parametrize("corruption",["shape","fp16","nan","target_other_label","invalid_mass"])
def test_corrupt_evidence_is_rejected(corruption):
    evidence=make_evidence()
    if corruption=="shape":evidence["wall_margin"]=evidence["wall_margin"][:,:1]
    if corruption=="fp16":evidence["wall_margin"]=evidence["wall_margin"].astype(np.float16)
    if corruption=="nan":evidence["door_target_logits"][0,0]=np.nan
    if corruption=="target_other_label":evidence["wall_other_labels"][0,0]=2
    if corruption=="invalid_mass":evidence["door_other_exp_sum"][0,0]=0
    with pytest.raises(ValueError):R.decode_evidence(evidence)


def test_nonfinite_logits_are_rejected_before_caching():
    logits=known_logits(12);logits[3,0,0]=float("nan")
    with pytest.raises(ValueError,match="finite"):R.head_evidence(logits)


def test_cache_roundtrip_and_mismatched_source_image_or_resolution(tmp_path,monkeypatch):
    image=tmp_path/"fixture.png";Image.new("RGB",(6,1),"white").save(image)
    evidence=make_evidence()
    def binding(image_path,max_side=768,device="cpu"):
        return {**copy.deepcopy(evidence["binding"]),"imageSha256":R.file_hash(image_path),"maxInputSide":max_side,"device":device}
    evidence["binding"]=binding(image)
    # Freeze the reference so deliberate source changes do not alter the saved fixture.
    reference=copy.deepcopy(evidence["binding"])
    monkeypatch.setattr(R,"cache_binding",lambda image_path,max_side=768,device="cpu":{**copy.deepcopy(reference),"imageSha256":R.file_hash(image_path),"maxInputSide":max_side,"device":device})
    cache=tmp_path/"evidence.npz";R.save_evidence(evidence,cache)
    restored=R.load_evidence(cache,image)
    assert restored["binding"]==evidence["binding"]
    for key in R._array_keys():assert np.array_equal(restored[key],evidence[key])
    with pytest.raises(ValueError,match="binding differs"):R.load_evidence(cache,image,max_side=1024)
    monkeypatch.setattr(R,"cache_binding",lambda *args,**kwargs:{**reference,"sourceSha256":{"mock.py":"changed-source"}})
    with pytest.raises(ValueError,match="binding differs"):R.load_evidence(cache,image)
    monkeypatch.setattr(R,"cache_binding",lambda *args,**kwargs:{**reference,"imageSha256":"changed-image"})
    with pytest.raises(ValueError,match="binding differs"):R.load_evidence(cache,image)


def test_source_hash_normalizes_only_crlf(tmp_path):
    lf=tmp_path/"lf.py";crlf=tmp_path/"crlf.py"
    lf.write_bytes(b"line1\nline2\n");crlf.write_bytes(b"line1\r\nline2\r\n")
    assert R.file_hash(lf,True)==R.file_hash(crlf,True)
    assert R.file_hash(lf)!=R.file_hash(crlf)


def test_real_zero_bias_matches_preserved_baseline_when_assets_ready():
    """Two real forwards on one existing sample; never a20-image evaluation."""
    from floorplan_backend.inference import predict_masks,WEIGHTS_PATH
    image=Path(__file__).resolve().parents[1]/"dist/data/floorplan/cubicasa_01.png"
    if not image.is_file() or not WEIGHTS_PATH.is_file():
        pytest.skip("Official checkpoint and existing real sample are required")
    baseline=predict_masks(image,max_side=768,device="cpu")
    evidence=R.compute_evidence(image,max_side=768,device="cpu")
    decoded=R.decode_evidence(evidence,0,0)
    for key in ["room_mask","icon_mask","room_confidence","icon_confidence"]:
        assert np.array_equal(decoded[key],baseline[key]),f"Actual zero-bias baseline mismatch for {key}"
    assert decoded["image"].size==baseline["image"].size
    assert evidence["binding"]["sourceHashFormat"]==R.SOURCE_HASH_FORMAT
    assert evidence["binding"]["checkpointSha256"].startswith("dd20b4e1")
