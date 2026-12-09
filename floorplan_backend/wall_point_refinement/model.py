"""A dedicated point gate cannot modify the preserved wall expert."""
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F


def prior_logits(cache):
    if "basePointLogits" in cache:return cache["basePointLogits"]
    return cache["baseJunctionLogits"].amax(1,keepdim=True)


def scaled_target(target):
    """Keep exact centers; express Gaussian support in normalized 128 coordinates."""
    array=target.detach().cpu().numpy()[0,0]
    positive=array>=.999
    if not positive.any():return torch.zeros_like(target)
    height,width=positive.shape
    distance=ndimage.distance_transform_edt(~positive,sampling=(128/height,128/width))
    value=np.exp(-distance**2/(2*1.5**2)).astype("float32")
    return torch.from_numpy(value)[None,None].to(target.device)


def focal(logits,target,positive_weight=2.):
    probability=logits.sigmoid()
    positive=(target>=.999).to(logits.dtype)
    first=-positive_weight*(1-probability).square()*F.logsigmoid(logits)*positive
    second=-probability.square()*F.logsigmoid(-logits)*(1-target).pow(4)*(1-positive)
    return (first.sum()+second.sum())/positive.sum().clamp_min(1)


class PointRefiner(nn.Module):
    """Binary junction confidence retains the official typed-head maximum prior."""
    def __init__(self,mode="fusion",channels=16):
        super().__init__()
        if mode not in ("affine","cnn","fusion"):raise ValueError("Unknown point architecture")
        self.mode=mode
        self.log_scale=nn.Parameter(torch.zeros(()))
        self.bias=nn.Parameter(torch.zeros(()))
        if mode!="affine":
            self.semantic=nn.Conv2d(256,channels,1)
            if mode=="fusion":
                self.shape=nn.Conv2d(256,channels,1)
                self.gate=nn.Sequential(nn.Conv2d(channels*2+2,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,1,1))
            self.refine=nn.Sequential(nn.Conv2d(channels+2,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))
            nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)

    def forward(self,cache):
        prior=prior_logits(cache)
        output=prior*torch.exp(.25*self.log_scale.tanh())+2*self.bias.tanh()
        if self.mode=="affine":return {"junctionLogits":output}
        semantic=self.semantic(cache["cubiFeatures"][0])
        size=semantic.shape[-2:]
        resize=lambda value:F.interpolate(value,size,mode="bilinear",align_corners=False)
        signals=torch.cat([resize(prior.sigmoid()),resize(cache["ink"])],1)
        if self.mode=="fusion":
            shape=resize(self.shape(cache["hawpFeatures"]))
            gate=self.gate(torch.cat([semantic,shape,signals],1)).sigmoid()
            feature=gate*semantic+(1-gate)*shape
        else:feature=semantic
        residual=8*self.refine(torch.cat([feature,signals],1)).tanh()
        output=output+F.interpolate(residual,prior.shape[-2:],mode="bilinear",align_corners=False)
        return {"junctionLogits":output}


class SplitModel(nn.Module):
    """Freeze wall inference and expose refined points as a separate task output."""
    def __init__(self,wall_expert,point_expert):
        super().__init__()
        self.wall_expert=wall_expert.requires_grad_(False).eval()
        self.point_expert=point_expert

    def train(self,mode=True):
        super().train(mode);self.wall_expert.eval()
        return self

    def forward(self,cache):
        with torch.no_grad():geometry=self.wall_expert(cache)
        point=self.point_expert(cache)["junctionLogits"]
        return {"wallLogits":geometry["wallLogits"],"junctionLogits":point,
                "geometryJunctionLogits":geometry["junctionLogits"]}

    @staticmethod
    def geometry_prediction(output):
        """The graph decoder consumes the preserved expert's junction hints."""
        return {"wallLogits":output["wallLogits"],"junctionLogits":output["geometryJunctionLogits"]}
