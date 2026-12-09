"""Loss, gradient, branch-identity and spatial-coordinate contracts."""
import numpy as np
import pytest
import torch
from torch import nn
from floorplan_backend.junction_repair.losses import point_loss,confident_teacher_loss,objective
from floorplan_backend.junction_repair.inference import JunctionBlend,line_support,rescore,line_mask
from floorplan_backend.junction_repair.metrics import junctions
from floorplan_backend.gate_learning.model import keypoint_loss,supervised_loss
from floorplan_backend.adaptation_v2.train import anchor_loss
from floorplan_backend.gate_learning.data import gaussian_points


@pytest.mark.parametrize("value,target,direction",[(-30.,1.,-1),(-20.,1.,-1),(20.,0.,1),(30.,0.,1)])
def test_stable_focal_recovers_confidently_wrong_gradient(value,target,direction):
    z=torch.tensor([value],requires_grad=True)
    loss=point_loss(z,torch.tensor([target]),"stable");loss.backward()
    assert torch.isfinite(loss) and direction*float(z.grad)>.9


def test_stable_focal_matches_legacy_inside_safe_probability_range():
    z=torch.linspace(-7,7,100).reshape(1,1,10,10)
    target=torch.rand_like(z);target[0,0,4,4]=1
    assert torch.allclose(point_loss(z,target,"stable"),keypoint_loss(z,target),atol=1e-5)


def test_balancing_changes_positive_term_only():
    z=torch.tensor([-1.,2.],requires_grad=True);target=torch.tensor([1.,0.])
    stable=point_loss(z,target,"stable");stable.backward();first=z.grad.clone();z.grad.zero_()
    balanced=point_loss(z,target,"balanced");balanced.backward()
    assert torch.allclose(z.grad[0],8*first[0])
    assert torch.allclose(z.grad[1],first[1])


def test_retention_has_no_teacher_gradient_and_ignores_low_confidence_background():
    teacher=torch.tensor([3.,-3.],requires_grad=True);student=torch.tensor([0.,1.],requires_grad=True)
    loss=confident_teacher_loss(student,teacher);loss.backward()
    assert teacher.grad is None and student.grad[0]!=0 and student.grad[1]==0


def test_empty_confident_teacher_is_finite():
    teacher=torch.full((1,1,5,5),-4.);student=torch.randn_like(teacher,requires_grad=True)
    loss=confident_teacher_loss(student,teacher);loss.backward()
    assert float(loss)==0 and torch.isfinite(student.grad).all()


class ConstantHead(nn.Module):
    def __init__(self,value):super().__init__();self.value=value
    def forward(self,features):return torch.full((1,2,4,4),self.value)


class ForbiddenHead(nn.Module):
    def forward(self,features):raise AssertionError("Inactive mixture branch was executed")


def test_alpha_zero_exactly_keeps_official_branch():
    model=JunctionBlend(ConstantHead(2.),ForbiddenHead(),0)
    assert torch.equal(model(torch.zeros(1)),torch.full((1,2,4,4),2.))


def test_alpha_one_only_uses_adapted_branch():
    model=JunctionBlend(ForbiddenHead(),ConstantHead(-1.),1)
    assert torch.equal(model(torch.zeros(1)),torch.full((1,2,4,4),-1.))


def test_line_support_uses_declared_pixel_center_coordinates():
    p=torch.zeros(1,1,4,4);p[:,:,1,:]=1
    lines=np.asarray([[.5,1.5,3.5,1.5],[.5,3.5,3.5,3.5]],dtype=np.float32)
    value=line_support(p,lines,(4,4),0)
    assert np.allclose(value,[1,0])
    assert np.allclose(line_support(p,lines,(4,4),2),[1,1])


def test_zero_support_exponent_preserves_scores_and_old_threshold():
    scores=np.asarray([.01,.05,.8],np.float32);support=np.asarray([.9,0,.2],np.float32)
    assert np.array_equal(rescore(scores,support,0),scores)
    lines=np.asarray([[0,0,3,0],[0,1,3,1],[0,2,3,2]],np.float32)
    mask=line_mask(lines,scores,(4,4))
    assert not mask[0].any() and mask[1].all() and mask[2].all()


def test_native_point_nms_does_not_erase_a_narrow_peak_during_resizing():
    logits=torch.full((1,1,768,768),-20.)
    logits[0,0,384,384]=3
    truth=torch.zeros(1,1,128,128);truth[0,0,64,64]=1
    result=junctions({"junctionLogits":logits},{"shapeJunction":truth})
    assert result["native"]["f1"]==1 and result["resampled128"]["f1"]==0


def test_existing_gaussian_targets_already_contain_unit_positive_centers():
    result=gaussian_points([(0,13.27,25.39),(2,55.15,35.7)],(64,64),(100,100))
    assert int((result>=.999).sum())==2


def test_legacy_fusion_objective_preserves_original_equations():
    torch.manual_seed(1)
    truth={"wall":torch.rand(1,1,8,8).round(),"junction":torch.zeros(1,13,8,8),
           "line":torch.rand(1,1,4,4).round(),"shapeJunction":torch.zeros(1,1,4,4)}
    truth["junction"][0,0,4,4]=1;truth["shapeJunction"][0,0,2,2]=1
    native={"wallMargin":torch.randn(1,1,8,8),"junctionLogits":torch.randn(1,13,8,8),
            "lineLogits":torch.randn(1,1,8,8),"shapeJunctionLogits":torch.randn(1,1,4,4)}
    prediction={"wallLogits":torch.randn(1,1,8,8),"junctionLogits":torch.randn(1,13,8,8),"native":native}
    batch={"baseWallMargin":torch.randn(1,1,8,8),"baseJunctionLogits":torch.randn(1,13,8,8)}
    legacy,_=supervised_loss(prediction,truth,joint=True);a,b=anchor_loss(prediction,truth,batch)
    current,_=objective(prediction,truth,"legacy","fusion",joint=True,batch=batch)
    assert torch.equal(current,legacy+.05*a+.005*b)
