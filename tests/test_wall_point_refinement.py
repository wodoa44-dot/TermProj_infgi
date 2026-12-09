"""Verify task isolation, unchanged peak anchors and scale-aware supervision."""
import numpy as np
import pytest
import torch
from torch import nn
from floorplan_backend.wall_point_refinement.model import PointRefiner,SplitModel,prior_logits,scaled_target,focal


def example():
    torch.manual_seed(4)
    return {"workSize":(64,96),"baseJunctionLogits":torch.randn(1,13,64,96),
            "cubiFeatures":[torch.randn(1,256,16,24)],"hawpFeatures":torch.randn(1,256,12,12),
            "ink":torch.rand(1,1,64,96)}


@pytest.mark.parametrize("mode",["affine","cnn","fusion"])
def test_new_point_branch_starts_at_exact_official_maximum(mode):
    cache=example();head=PointRefiner(mode)
    assert torch.equal(head(cache)["junctionLogits"],cache["baseJunctionLogits"].amax(1,keepdim=True))
    assert torch.equal(head(cache)["junctionLogits"].sigmoid(),cache["baseJunctionLogits"].sigmoid().amax(1,keepdim=True))


def test_cnn_control_does_not_read_shape_features():
    cache=example();cache.pop("hawpFeatures")
    assert PointRefiner("cnn")(cache)["junctionLogits"].shape==(1,1,64,96)


def test_fusion_refinement_can_backpropagate_to_both_feature_projections():
    cache=example();model=PointRefiner("fusion")
    with torch.no_grad():model.refine[-1].weight.fill_(.01)
    model(cache)["junctionLogits"].square().mean().backward()
    assert model.semantic.weight.grad.abs().sum()>0
    assert model.shape.weight.grad.abs().sum()>0
    assert sum(p.grad.abs().sum() for p in model.gate.parameters())>0


def test_scaled_gaussian_keeps_centers_and_normalized_support():
    truth=torch.zeros(1,1,256,512);truth[0,0,128,256]=1.
    target=scaled_target(truth)
    assert torch.equal(target>=.999,truth.bool())
    assert target[0,0,128,260]==pytest.approx(target[0,0,130,256])
    assert target[0,0,128,260]==pytest.approx(np.exp(-1/(2*1.5**2)))
    assert scaled_target(torch.zeros_like(truth)).count_nonzero()==0


def test_stable_focal_recovers_confidently_missed_positive():
    logits=torch.tensor([[[[-30.]]]],requires_grad=True)
    loss=focal(logits,torch.ones_like(logits),2.)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad.item() < -1.9


class WallExpert(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor(2.))
        self.norm=nn.BatchNorm2d(1)
    def forward(self,cache):
        base=prior_logits(cache)
        return {"wallLogits":base*self.weight,"junctionLogits":cache["baseJunctionLogits"]}


def test_point_updates_cannot_modify_wall_or_decoder_hints():
    cache=example();model=SplitModel(WallExpert(),PointRefiner("fusion")).train()
    before=model(cache)
    assert not model.wall_expert.training and not model.wall_expert.norm.training
    assert all(not p.requires_grad for p in model.wall_expert.parameters())
    opt=torch.optim.Adam(model.point_expert.parameters(),lr=.01)
    for _ in range(2):
        opt.zero_grad();model(cache)["junctionLogits"].square().mean().backward();opt.step()
    after=model(cache)
    assert torch.equal(before["wallLogits"],after["wallLogits"])
    assert torch.equal(before["geometryJunctionLogits"],after["geometryJunctionLogits"])
    assert not torch.equal(before["junctionLogits"],after["junctionLogits"])
    geometry=model.geometry_prediction(after)
    assert torch.equal(geometry["junctionLogits"],cache["baseJunctionLogits"])
    assert geometry["junctionLogits"].shape[1]==13
    assert after["junctionLogits"].shape[1]==1


def test_validation_can_record_an_empty_prediction_without_fake_precision():
    from floorplan_backend.wall_point_refinement.study import score
    cache=example();cache["baseJunctionLogits"].fill_(-30)
    truth=torch.zeros(1,1,128,128);truth[0,0,64,64]=1.
    result=score(PointRefiner("affine"),[({"id":"empty-prediction"},cache,{"shapeJunction":truth})],"cpu")
    assert result["nativeF1"]==0.
    assert result["precision"] is None
    assert result["recall"]==0.
