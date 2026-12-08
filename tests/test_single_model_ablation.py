"""Enforce real branch removal and honest common-task measurements."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch import nn

from floorplan_backend.single_model_ablation.model import CNNOnly, HAWPOnly, inputs, native_loss, make, raster
from floorplan_backend.single_model_ablation.metrics import measure, aggregate, heatmap_score
from floorplan_backend.adaptation_v2.features import targets


def cubi():
    return SimpleNamespace(conv4_=nn.Conv2d(256,44,1),
                           upsample=nn.ConvTranspose2d(44,44,4,stride=4))


def hawp():
    heads=nn.ModuleList([nn.Identity(),nn.Identity(),nn.Identity(),nn.Conv2d(256,2,1)])
    return SimpleNamespace(heatmap_decoder=nn.Sequential(nn.Conv2d(256,8,1),nn.PixelShuffle(2)),
        backbone=SimpleNamespace(score=[SimpleNamespace(heads=heads)]))


def cache():
    return {"workSize":(16,20),
            "cubiFeatures":[torch.randn(1,256,4,5) if turn%2==0 else torch.randn(1,256,5,4) for turn in range(4)],
            "hawpFeatures":torch.randn(1,256,4,4)}


def truth():
    junction=torch.zeros(1,13,16,20);junction[0,0,8,10]=1
    binary=torch.zeros(1,1,4,4);binary[0,0,2,2]=1
    return {"wall":torch.rand(1,1,16,20).round(),"junction":junction,
            "line":torch.rand(1,1,4,4).round(),"shapeJunction":binary}


@pytest.mark.parametrize("arm",["cnn_only","hawp_only"])
def test_branch_runs_without_other_model_inputs(arm):
    source=cache()
    selected=inputs(source,arm,"cpu")
    expected={"workSize","cubiFeatures"} if arm=="cnn_only" else {"workSize","hawpFeatures"}
    assert set(selected)==expected
    model=CNNOnly(cubi()) if arm=="cnn_only" else HAWPOnly(hawp())
    prediction=model(selected)
    assert "gates" not in prediction
    assert ("wallLogits" in prediction)==(arm=="cnn_only")
    assert ("lineLogits" in prediction)==(arm=="hawp_only")
    loss,_=native_loss(prediction,truth(),arm)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(float(p.grad.abs().sum()) for p in model.parameters())>0


@pytest.mark.parametrize("arm",["cnn_only","hawp_only"])
def test_peer_features_masks_and_anchors_cannot_change_output(arm):
    source=cache()
    model=CNNOnly(cubi()) if arm=="cnn_only" else HAWPOnly(hawp())
    before=model(inputs(source,arm,"cpu"))
    peer="hawpFeatures" if arm=="cnn_only" else "cubiFeatures"
    source[peer]=object()
    source.update(baseWallMargin=object(),evidence=object(),initialNativeWallMargin=object())
    after=model(inputs(source,arm,"cpu"))
    for key in before:
        assert torch.equal(before[key],after[key])


def test_cnn_native_parameter_scope():
    model=CNNOnly(cubi())
    assert sum(p.numel() for p in model.parameters())==42328
    assert set(name.split(".")[0] for name,_ in model.named_parameters())=={"cubi_output","cubi_upsample"}


def test_cnn_factory_never_loads_hawp():
    with patch("floorplan_backend.inference.load_model",return_value=cubi()),patch(
        "floorplan_backend.hawp_model.load_hawp",side_effect=AssertionError("Hidden HAWP load")):
        assert isinstance(make("cnn_only","cpu"),CNNOnly)


def test_hawp_factory_never_loads_cnn():
    with patch("floorplan_backend.hawp_model.load_hawp",return_value=hawp()),patch(
        "floorplan_backend.inference.load_model",side_effect=AssertionError("Hidden CNN load")):
        assert isinstance(make("hawp_only","cpu"),HAWPOnly)


def test_hawp_cannot_invent_wall_occupancy():
    source={"workSize":(16,20),"hawpFeatures":torch.randn(1,256,4,4)}
    model=HAWPOnly(hawp())
    mask,wall=raster(model(source),source,"hawp_only")
    assert mask.shape==(16,20) and wall is None
    rooms=np.zeros((16,20),dtype=np.uint8);rooms[8,:]=2
    value=measure(mask,wall,rooms,(16,20))
    summary=aggregate([value])
    assert value["wallIoU"] is None and summary["wallIoU"] is None
    assert value["wallIntersection"] is None and value["wallUnion"] is None


def test_same_geometry_scores_perfectly_for_both_output_types():
    rooms=np.zeros((40,50),dtype=np.uint8)
    rooms[8:12,5:45]=2;rooms[8:32,24:28]=2
    mask=rooms==2
    cnn=measure(mask,mask,rooms,(40,50))
    hawp_value=measure(mask,None,rooms,(40,50))
    assert cnn["centerline"]==hawp_value["centerline"]==1
    assert cnn["junction"]==hawp_value["junction"]==1
    assert cnn["wallIoU"]==1 and hawp_value["wallIoU"] is None


def test_held_out_annotations_rejected_during_training():
    with pytest.raises(ValueError,match="Held-out"):
        targets({"partition":"test"},{},device="cpu")


def test_separate_heatmap_metric_has_common_binary_target():
    actual=torch.zeros(1,1,128,128);actual[0,0,64,64]=1
    logits=torch.full((1,13,128,128),-20.);logits[0,4,64,64]=20.
    result=heatmap_score({"junctionLogits":logits},{"shapeJunction":actual})
    assert result["f1"]==1
