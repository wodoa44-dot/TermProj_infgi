"""Controlled heatmap objectives; legacy code and its checkpoints stay intact."""
import torch
from torch.nn import functional as F
from ..gate_learning.model import keypoint_loss, wall_loss, resize


def point_loss(logits,target,condition):
    """Logit-domain focal loss retains gradients at confidently wrong points."""
    if condition=="legacy":
        return keypoint_loss(logits,target)
    probability=logits.sigmoid()
    positive=(target>=.999).to(logits.dtype)
    negative=1-positive
    positive_weight=1. if condition=="stable" else 8.
    first=-positive_weight*(1-probability).square()*F.logsigmoid(logits)*positive
    second=-probability.square()*F.logsigmoid(-logits)*(1-target).pow(4)*negative
    return (first.sum()+second.sum())/positive.sum().clamp_min(1)


def confident_teacher_loss(student,teacher):
    """Preserve a frozen teacher's high-confidence peaks, not its whole background."""
    weight=(teacher.detach().sigmoid()>=.7).to(student.dtype)
    return ((student-teacher.detach()).square()*weight).sum()/weight.sum().clamp_min(1)


def objective(prediction,truth,condition,family,joint=False,teacher_hawp=None,batch=None):
    """Change only declared heatmap supervision and peak-retention terms."""
    if family=="hawp":
        line_target=resize(truth["line"],prediction["lineLogits"].shape[-2:])
        line=F.binary_cross_entropy_with_logits(prediction["lineLogits"],line_target,
                                                pos_weight=line_target.new_tensor(8.))
        point=point_loss(prediction["junctionLogits"],truth["shapeJunction"],condition)
        loss=line+.1*point
        preserve=confident_teacher_loss(prediction["junctionLogits"],teacher_hawp) if condition=="retained" else loss.new_zeros(())
        loss=loss+.05*preserve
        return loss,{"line":float(line.detach()),"point":float(point.detach()),"retention":float(preserve.detach())}
    wall=wall_loss(prediction["wallLogits"],truth["wall"])
    point=point_loss(prediction["junctionLogits"],truth["junction"],condition)
    loss=wall+.05*point
    parts={"wall":float(wall.detach()),"point":float(point.detach())}
    if joint:
        native=prediction["native"]
        semantic=wall_loss(native["wallMargin"],truth["wall"])
        typed=point_loss(native["junctionLogits"],truth["junction"],condition)
        target=resize(truth["line"],native["lineLogits"].shape[-2:])
        line=F.binary_cross_entropy_with_logits(native["lineLogits"],target,pos_weight=target.new_tensor(8.))
        shape=point_loss(native["shapeJunctionLogits"],truth["shapeJunction"],condition)
        loss=loss+.1*semantic+.005*typed+.05*line+.005*shape
        parts.update(nativeWall=float(semantic.detach()),nativePoint=float(typed.detach()),
                     line=float(line.detach()),shapePoint=float(shape.detach()))
    from ..adaptation_v2.train import anchor_loss
    anchor_wall,anchor_junction=anchor_loss(prediction,truth,batch)
    loss=loss+.05*anchor_wall+.005*anchor_junction
    if condition=="retained":
        retention=confident_teacher_loss(prediction["junctionLogits"],batch["baseJunctionLogits"])
        if joint:
            retention=retention+confident_teacher_loss(prediction["native"]["junctionLogits"],batch["initialNativeJunctionLogits"])
            retention=retention+confident_teacher_loss(prediction["native"]["shapeJunctionLogits"],teacher_hawp)
        loss=loss+.05*retention
        parts["retention"]=float(retention.detach())
    return loss,parts
