"""Rotation alignment and score-mass fixtures; one existing real image smoke."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from floorplan_backend import refine_inference as R
from floorplan_backend import rotation_wall as W


def evidence_fixture(other_label=1,shape=(3,5)):
    room=torch.full((12,*shape),-100.,dtype=torch.float32)
    icon=torch.full((11,*shape),-100.,dtype=torch.float32)
    room[other_label]=0;room[2]=-1.1;icon[0]=0;icon[2]=-.2
    evidence={"image":Image.new("RGB",(shape[1],shape[0]),"white"),
        "binding":{"schemaVersion":1,"imageSize":{"width":shape[1],"height":shape[0]},"maxInputSide":768,"device":"cpu", "threads":torch.get_num_threads(),
                   "sourceSha256":{"fixture.py":"fixture-sha"},"imageSha256":"fixture-image","checkpointSha256":"fixture-checkpoint"},
        "inference":{"inferenceSeconds":.01,"inputSize":{"width":shape[1],"height":shape[0]},"fixture":"Explicit known scores, not a model benchmark"}}
    for prefix,group,logits in [("wall","room",room),("door","icon",icon)]:
        for key,value in R.head_evidence(logits).items():
            evidence[f"{group}_{key}" if key.startswith("baseline_") else f"{prefix}_{key}"]=value
    evidence["wall_ensemble_probability"]=np.full(shape,.75,dtype=np.float32)
    return evidence


def test_alpha_zero_exactly_preserves_original_wall_and_fixed_door_decoder():
    evidence=evidence_fixture();old=R.decode_evidence(evidence,wall_bias=0,door_bias=1)
    result=W.decode_rotation(evidence,wall_alpha=0,door_bias=1)
    for key in ["room_mask","icon_mask","room_confidence","icon_confidence"]:
        assert np.array_equal(result[key],old[key])
    assert result["inference"]["wallRotationSelection"]["baselineWallExactWhenAlphaZero"]


@pytest.mark.parametrize("alpha",[.25,.5,.75,1.])
def test_mixed_wall_score_and_nonwall_mass_match_known_arithmetic(alpha):
    evidence=evidence_fixture();before=evidence["wall_target_probability"].copy()
    result=W.decode_rotation(evidence,wall_alpha=alpha,door_bias=0)
    q=np.float32(1-alpha)*before+np.float32(alpha)*np.float32(.75)
    other=(np.float32(1)-q)/evidence["wall_other_exp_sum"]
    expected=np.where(q>other,2,1).astype(np.uint8)
    assert np.array_equal(result["room_mask"],expected)
    np.testing.assert_array_equal(result["room_confidence"],np.maximum(q,other))
    assert np.array_equal(evidence["wall_target_probability"],before),"Decoding must not change baseline evidence"
    assert np.array_equal(result["icon_mask"],evidence["icon_baseline_mask"])


@pytest.mark.parametrize("other_label,expected",[(1,1),(3,2)])
def test_exact_score_tie_uses_original_class_index_order(other_label,expected):
    evidence=evidence_fixture(other_label)
    evidence["wall_ensemble_probability"].fill(.5)
    assert np.all(evidence["wall_other_exp_sum"]==1)
    result=W.decode_rotation(evidence,wall_alpha=1,door_bias=0)
    assert np.all(result["room_mask"]==expected)
    assert np.all(result["room_confidence"]==.5)


@pytest.mark.parametrize("turns",[0,1,2,3])
def test_inverse_rotations_restore_an_odd_nonsquare_map_without_resampling(turns):
    original=np.arange(15,dtype=np.float32).reshape(3,5)/np.float32(14)
    view=np.rot90(original,turns).copy()
    restored=W.invert_wall_view(view,turns,original.shape)
    assert np.array_equal(restored,original)


@pytest.mark.parametrize("alpha",[-.25,.1,1.25,float("nan"),float("inf")])
def test_only_predeclared_finite_mix_weights_are_allowed(alpha):
    with pytest.raises(ValueError,match="wall_alpha"):W.decode_rotation(evidence_fixture(),wall_alpha=alpha)


@pytest.mark.parametrize("invalid",["shape","fp16","nan","negative","too_large"])
def test_invalid_ensemble_evidence_is_rejected(invalid):
    evidence=evidence_fixture()
    if invalid=="shape":evidence["wall_ensemble_probability"]=np.zeros((2,5),dtype=np.float32)
    if invalid=="fp16":evidence["wall_ensemble_probability"]=evidence["wall_ensemble_probability"].astype(np.float16)
    if invalid=="nan":evidence["wall_ensemble_probability"][0,0]=np.nan
    if invalid=="negative":evidence["wall_ensemble_probability"][0,0]=-.1
    if invalid=="too_large":evidence["wall_ensemble_probability"][0,0]=1.1
    with pytest.raises(ValueError,match="ensemble"):W.decode_rotation(evidence,wall_alpha=.5)


def test_streaming_rotation_contract_with_an_explicit_fake_network(monkeypatch):
    """Known per-pixel scoring model verifies preprocessing and inverse geometry."""
    import floorplan_backend.inference as inference
    evidence=evidence_fixture();raw=np.arange(45,dtype=np.uint8).reshape(3,5,3)*5
    evidence["image"]=Image.fromarray(raw)
    normalized=torch.from_numpy(raw.copy()).permute(2,0,1).float()*2/255-1
    logits=torch.zeros((12,3,5));logits[2]=normalized[0]*2
    for key,value in R.head_evidence(logits).items():
        evidence[f"room_{key}" if key.startswith("baseline_") else f"wall_{key}"]=value
    original_binding=copy.deepcopy(evidence["binding"])
    monkeypatch.setattr(R,"compute_evidence",lambda *args,**kwargs:evidence)
    captured=[]
    class FakeModel:
        def __call__(self,tensor):
            captured.append(tensor.clone())
            output=torch.zeros((1,44,*tensor.shape[-2:]),dtype=torch.float32)
            output[:,23]=tensor[:,0]*2
            return output
    monkeypatch.setattr(inference,"load_model",lambda **kwargs:FakeModel())
    result=W.compute_rotation_evidence("EXPLICIT_FAKE_IMAGE_PATH",768,"cpu")
    assert len(captured)==3
    for tensor,turns in zip(captured,[1,2,3]):
        assert torch.equal(tensor,torch.rot90(normalized.unsqueeze(0),turns,(-2,-1)))
    np.testing.assert_allclose(result["wall_ensemble_probability"],result["wall_target_probability"],atol=1e-7,rtol=1e-6)
    assert result["wall_ensemble_probability"].dtype==np.float32
    assert result["rotation_baseline_binding"]==original_binding
    assert "floorplan_backend/rotation_wall.py" in result["binding"]["sourceSha256"]
    assert result["rotation_binding"]["sourceHashFormat"]==R.SOURCE_HASH_FORMAT
    assert [v["quarterTurns"] for v in result["rotation_view_timings"]]==[0,1,2,3]


def test_real_rotation_evidence_preserves_original_odd_height_when_assets_ready():
    """One real existing sample, four views; no20-image development/test run."""
    from floorplan_backend.inference import WEIGHTS_PATH
    image=Path(__file__).resolve().parents[1]/"dist/data/floorplan/cubicasa_01.png"
    if not image.is_file() or not WEIGHTS_PATH.is_file():
        pytest.skip("Official checkpoint and existing real sample are required")
    evidence=W.compute_rotation_evidence(image,max_side=768,device="cpu")
    width,height=evidence["image"].size
    assert height%2==1 and width!=height
    assert evidence["wall_ensemble_probability"].shape==(height,width)
    assert np.all(np.isfinite(evidence["wall_ensemble_probability"]))
    assert np.all((evidence["wall_ensemble_probability"]>=0)&(evidence["wall_ensemble_probability"]<=1))
    baseline=R.decode_evidence(evidence,0,1);unchanged=W.decode_rotation(evidence,0,1)
    assert np.array_equal(unchanged["room_mask"],baseline["room_mask"])
    assert np.array_equal(unchanged["room_confidence"],baseline["room_confidence"])
    assert len(evidence["rotation_view_timings"])==4
    rotated=W.decode_rotation(evidence,.5,1)
    assert rotated["room_mask"].shape==(height,width)
    assert rotated["icon_mask"].shape==(height,width)
