"""Use trained line evidence in the actual verified HAWP output, without CNN."""
from copy import deepcopy
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..hawp_model import load_hawp


class JunctionBlend(nn.Module):
    """A validation-selected prior/adaptation mixture; endpoints are unchanged."""
    def __init__(self,official,adapted,alpha):
        super().__init__()
        self.official=deepcopy(official).requires_grad_(False)
        self.adapted=deepcopy(adapted).requires_grad_(False)
        self.alpha=float(alpha)

    def forward(self,features):
        if self.alpha==0:return self.official(features)
        if self.alpha==1:return self.adapted(features)
        first=self.official(features);second=self.adapted(features)
        margin=(1-self.alpha)*(first[:,1:2]-first[:,:1])+self.alpha*(second[:,1:2]-second[:,:1])
        return torch.cat((torch.zeros_like(margin),margin),1)


def sparse_model(native,device="cuda",alpha=1.):
    base=deepcopy(load_hawp(device)).eval()
    base.heatmap_decoder.load_state_dict(native.hawp_lines.state_dict())
    base.backbone.score[-1].heads[3]=JunctionBlend(base.backbone.score[-1].heads[3],
                                                native.hawp_junctions,alpha)
    return base.eval()


def update_sparse(base,native):
    base.heatmap_decoder.load_state_dict(native.hawp_lines.state_dict())
    base.backbone.score[-1].heads[3].adapted.load_state_dict(native.hawp_junctions.state_dict())


def image_tensor(path,device):
    from PIL import Image
    image=Image.open(path).convert("RGB")
    gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
    return torch.from_numpy(cv2.resize(gray,(512,512)).copy()).float()[None,None].to(device)/255


def verified_lines(detector,tensor,work_size):
    height,width=work_size
    with torch.inference_mode():result=detector(tensor,[{"width":width,"height":height,"filename":""}])
    result=result[0] if isinstance(result,tuple) else result
    lines=result.get("lines_pred");scores=result.get("lines_score")
    if lines is None:
        return np.empty((0,4),dtype=np.float32),np.empty(0,dtype=np.float32)
    return lines.detach().cpu().numpy(),scores.detach().cpu().numpy()


def line_support(probability,lines,work_size,radius=0):
    """32 samples use HAWP's edge-coordinate convention with align_corners=False."""
    if not len(lines):return np.empty(0,dtype=np.float32)
    if radius:
        probability=F.max_pool2d(probability,2*radius+1,stride=1,padding=radius)
    height,width=work_size
    coordinates=torch.as_tensor(lines,dtype=probability.dtype,device=probability.device).reshape(-1,2,2)
    t=torch.linspace(0,1,32,device=probability.device)[None,:,None]
    points=coordinates[:,:1]+t*(coordinates[:,1:]-coordinates[:,:1])
    scale=points.new_tensor([width,height])
    grid=(2*points/scale-1)[None]
    sampled=F.grid_sample(probability,grid,mode="bilinear",padding_mode="zeros",align_corners=False)
    return sampled[0,0].mean(-1).detach().cpu().numpy()


def rescore(scores,support,exponent):
    """Exponent zero is exactly the old verifier score; no threshold fitting."""
    if exponent==0:return scores.copy()
    return scores*np.maximum(support,1e-6)**float(exponent)


def line_mask(lines,scores,work_size):
    height,width=work_size
    mask=np.zeros((height,width),dtype=np.uint8)
    for line in lines[scores>=.05]:
        a,b=np.rint(line.reshape(2,2)).astype(int)
        cv2.line(mask,tuple(a),tuple(b),1,1,lineType=cv2.LINE_8)
    return mask.astype(bool)
