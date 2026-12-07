"""Train a spatial gate and selected native pretrained output heads.

The two original backbone weights stay frozen. Joint training updates actual
CubiCasa output and HAWP line-heatmap/junction heads, not a renamed rule score.
Native features are cached in FP32; no NumPy/polygon operation is on the
differentiable path. Non-Wall semantic labels and opening masks stay baseline.
"""
from __future__ import annotations
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def resize(value, size):
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


def logit(value):
    return torch.logit(value.clamp(1e-5, 1 - 1e-5))


class NativeHeads(nn.Module):
    """Copy only selected native heads; never mutate a shared inference model."""
    def __init__(self, cubi, hawp):
        super().__init__()
        self.cubi_output = deepcopy(cubi.conv4_)
        self.cubi_upsample = deepcopy(cubi.upsample)
        self.hawp_lines = deepcopy(hawp.heatmap_decoder)
        self.hawp_junctions = deepcopy(hawp.backbone.score[-1].heads[3])

    def train(self, mode=True):
        super().train(mode)
        # Single-image batches must not overwrite the pretrained BN statistics.
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, cache):
        height, width = cache["workSize"]
        wall_scores, first_rooms, junctions = [], None, None
        for turn, features in enumerate(cache["cubiFeatures"]):
            output = self.cubi_upsample(self.cubi_output(features))
            size = (width, height) if turn % 2 else (height, width)
            rooms = resize(output[:, 21:33], size).softmax(1)
            wall_scores.append(torch.rot90(rooms[:, 2:3], -turn, (-2, -1)))
            if turn == 0:
                first_rooms = rooms
                junctions = resize(output[:, :13].sigmoid(), (height, width))
        wall = torch.stack(wall_scores).mean(0)
        non_wall = first_rooms.clone()
        non_wall[:, 2:3] = 0
        conditional_other = non_wall.max(1, keepdim=True).values / (1 - first_rooms[:, 2:3]).clamp_min(1e-5)
        wall_margin = logit(wall) - conditional_other.clamp_min(1e-5).log()
        shape_features = cache["hawpFeatures"]
        line_output = self.hawp_lines(shape_features)
        junction_output = self.hawp_junctions(shape_features)
        return {"wallMargin": wall_margin, "junctionLogits": logit(junctions),
                "lineLogits": line_output[:, 1:2] - line_output[:, :1],
                "shapeJunctionLogits": junction_output[:, 1:2] - junction_output[:, :1]}


class SpatialFusion(nn.Module):
    """Two spatial gates fuse aligned semantic/shape features and native scores."""
    def __init__(self, channels=16, residual_bound=1.5):
        super().__init__()
        self.semantic_projection = nn.Conv2d(256, channels, 1)
        self.shape_projection = nn.Conv2d(256, channels, 1)
        self.gates = nn.Sequential(nn.Conv2d(2 * channels + 5, 24, 3, padding=1),
                                   nn.ReLU(), nn.Conv2d(24, 2, 1))
        self.wall_residual = nn.Conv2d(channels + 5, 1, 1)
        self.junction_residual = nn.Conv2d(channels + 5, 13, 1)
        self.residual_bound = residual_bound
        # Zero residual starts at the exact baseline anchors. Gate gradients
        # become nonzero after the first residual-head update.
        for head in (self.wall_residual, self.junction_residual):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, cache, native):
        size = cache["cubiFeatures"][0].shape[-2:]
        semantic = self.semantic_projection(cache["cubiFeatures"][0])
        shape = resize(self.shape_projection(cache["hawpFeatures"]), size)
        signals = torch.cat([resize(native["wallMargin"], size).sigmoid(),
                             resize(native["junctionLogits"].sigmoid().amax(1, keepdim=True), size),
                             resize(native["lineLogits"], size).sigmoid(),
                             resize(native["shapeJunctionLogits"], size).sigmoid(),
                             resize(cache["ink"], size)], 1)
        gates = self.gates(torch.cat([semantic, shape, signals], 1)).sigmoid()
        fused_wall = gates[:, :1] * semantic + (1 - gates[:, :1]) * shape
        fused_junction = gates[:, 1:2] * semantic + (1 - gates[:, 1:2]) * shape
        wall_delta = self.residual_bound * self.wall_residual(torch.cat([fused_wall, signals], 1)).tanh()
        junction_delta = self.residual_bound * self.junction_residual(torch.cat([fused_junction, signals], 1)).tanh()
        work_size = cache["workSize"]
        # A native-head delta preserves the exact original full-resolution
        # decoder margin when the copied pretrained heads are unchanged.
        wall = (cache["baseWallMargin"] + (native["wallMargin"] - cache["initialNativeWallMargin"])
                + resize(wall_delta, work_size))
        junction = (cache["baseJunctionLogits"] + (native["junctionLogits"] - cache["initialNativeJunctionLogits"])
                    + resize(junction_delta, work_size))
        return {"wallLogits": wall, "junctionLogits": junction, "gates": gates}


class GateModel(nn.Module):
    def __init__(self, cubi, hawp):
        super().__init__()
        self.native = NativeHeads(cubi, hawp)
        self.fusion = SpatialFusion()

    def configure(self, stage):
        if stage not in ("gate", "joint"):
            raise ValueError("Stage must be gate or joint")
        for parameter in self.native.parameters():
            parameter.requires_grad_(stage == "joint")
        for parameter in self.fusion.parameters():
            parameter.requires_grad_(True)
        self.native.eval()

    def forward(self, cache):
        native = self.native(cache)
        return {**self.fusion(cache, native), "native": native}


def keypoint_loss(logits, target):
    """Focal heatmap loss normalizes by annotated points, not empty pixels."""
    probability = logits.sigmoid().clamp(1e-5, 1 - 1e-5)
    positive = (target >= .999).to(probability.dtype)
    negative = (target < .999).to(probability.dtype)
    positive_loss = -(1 - probability).square() * probability.log() * positive
    negative_loss = -probability.square() * (1 - probability).log() * (1 - target).pow(4) * negative
    return (positive_loss.sum() + negative_loss.sum()) / positive.sum().clamp_min(1)


def wall_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(2.0))
    probability = logits.sigmoid()
    dice = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + .5 * dice


def supervised_loss(prediction, targets, joint=False):
    loss_wall = wall_loss(prediction["wallLogits"], targets["wall"])
    loss_junction = keypoint_loss(prediction["junctionLogits"], targets["junction"])
    loss = loss_wall + .05 * loss_junction
    values = {"wall": loss_wall, "junction": loss_junction}
    if joint:
        native = prediction["native"]
        semantic = wall_loss(native["wallMargin"], targets["wall"])
        typed = keypoint_loss(native["junctionLogits"], targets["junction"])
        line_target = resize(targets["line"], native["lineLogits"].shape[-2:])
        line = F.binary_cross_entropy_with_logits(native["lineLogits"], line_target,
                                                  pos_weight=line_target.new_tensor(8.0))
        shape_target = targets["shapeJunction"]
        shape_junction = keypoint_loss(native["shapeJunctionLogits"], shape_target)
        loss = loss + .1 * semantic + .005 * typed + .05 * line + .005 * shape_junction
        values.update(nativeWall=semantic, nativeJunction=typed, shapeLine=line, shapeJunction=shape_junction)
    return loss, {name: float(value.detach()) for name, value in values.items()}
