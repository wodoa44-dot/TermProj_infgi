"""Fine-tune native heads with one image encoder present from initialization.

The CNN branch never constructs HAWP or a fusion gate. The HAWP branch never
constructs CubiCasa or reads its semantic masks, margins, room labels or anchors.
Official backbones remain frozen, matching the earlier head-adaptation scope.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ..gate_learning.model import resize, logit, wall_loss, keypoint_loss


class CNNOnly(nn.Module):
    """Copy only the two native CubiCasa prediction modules."""
    input_keys = ("workSize", "cubiFeatures")

    def __init__(self, cubi):
        super().__init__()
        self.cubi_output = deepcopy(cubi.conv4_)
        self.cubi_upsample = deepcopy(cubi.upsample)

    def forward(self, cache):
        height, width = cache["workSize"]
        walls, first_rooms, junctions = [], None, None
        for turn, features in enumerate(cache["cubiFeatures"]):
            output = self.cubi_upsample(self.cubi_output(features))
            size = (width, height) if turn % 2 else (height, width)
            rooms = resize(output[:, 21:33], size).softmax(1)
            walls.append(torch.rot90(rooms[:, 2:3], -turn, (-2, -1)))
            if turn == 0:
                first_rooms = rooms
                junctions = resize(output[:, :13], (height, width))
        wall = torch.stack(walls).mean(0)
        other = first_rooms.clone()
        other[:, 2:3] = 0
        competitor = other.max(1, keepdim=True).values / (1-first_rooms[:, 2:3]).clamp_min(1e-5)
        return {"wallLogits": logit(wall)-competitor.clamp_min(1e-5).log(),
                "junctionLogits": junctions,
                "railingMask": first_rooms.argmax(1, keepdim=True) == 8}


class HAWPOnly(nn.Module):
    """Keep HAWP's native dense line and binary junction tasks; no wall fill."""
    input_keys = ("workSize", "hawpFeatures")

    def __init__(self, hawp):
        super().__init__()
        self.hawp_lines = deepcopy(hawp.heatmap_decoder)
        self.hawp_junctions = deepcopy(hawp.backbone.score[-1].heads[3])

    def train(self, mode=True):
        super().train(mode)
        # Preserve official BatchNorm statistics for single-image minibatches.
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, cache):
        features = cache["hawpFeatures"]
        lines = self.hawp_lines(features)
        junctions = self.hawp_junctions(features)
        return {"lineLogits": lines[:, 1:2]-lines[:, :1],
                "junctionLogits": junctions[:, 1:2]-junctions[:, :1]}


def inputs(cache, arm, device):
    """Whitelist model inputs, rather than mask a second branch with zeros."""
    keys = CNNOnly.input_keys if arm == "cnn_only" else HAWPOnly.input_keys
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device)
        if isinstance(value, list):
            return [move(item) for item in value]
        return value
    if arm not in ("cnn_only", "hawp_only"):
        raise ValueError("Not a strict single-model arm")
    return {key: move(cache[key]) for key in keys}


def make(arm, device="cuda"):
    """Lazy imports ensure a single-model run loads only its own checkpoint."""
    if arm == "cnn_only":
        from ..inference import load_model
        result = CNNOnly(load_model(device=device))
    elif arm == "hawp_only":
        from ..hawp_model import load_hawp
        result = HAWPOnly(load_hawp(device))
    elif arm == "fusion":
        from ..gate_learning.cache import model
        from ..gate_learning.model import GateModel
        cubi, hawp = model(device)
        result = GateModel(cubi, hawp)
    else:
        raise ValueError("Unknown arm")
    return result.to(device)


def native_loss(prediction, truth, arm):
    """Model-specific native supervision; no semantic target is invented for HAWP."""
    if arm == "cnn_only":
        wall = wall_loss(prediction["wallLogits"], truth["wall"])
        junction = keypoint_loss(prediction["junctionLogits"], truth["junction"])
        loss, parts = wall+.05*junction, {"wall": wall, "junction": junction}
    elif arm == "hawp_only":
        target = resize(truth["line"], prediction["lineLogits"].shape[-2:])
        line = F.binary_cross_entropy_with_logits(prediction["lineLogits"], target,
                                                  pos_weight=target.new_tensor(8.))
        junction = keypoint_loss(prediction["junctionLogits"], truth["shapeJunction"])
        loss, parts = line+.1*junction, {"line": line, "junction": junction}
    else:
        raise ValueError("Use the preserved joint loss for fusion")
    return loss, {name: float(value.detach()) for name, value in parts.items()}


def raster(prediction, cache, arm):
    """Convert native outputs to a common work grid without the graph decoder."""
    size = tuple(cache["workSize"])
    if arm == "hawp_only":
        structure = resize(prediction["lineLogits"].sigmoid(), size) > .5
        return structure[0, 0].detach().cpu().numpy(), None
    wall = prediction["wallLogits"] > 0
    if arm == "cnn_only":
        railing = prediction["railingMask"]
    else:
        # Full references may use their own CNN anchor; never called for HAWP-only.
        import cv2
        from ..gate_learning.cache import unpack_evidence
        reference = unpack_evidence(cache["evidence"])["room_mask"]
        array = cv2.resize((reference == 8).astype("uint8"), size[::-1],
                           interpolation=cv2.INTER_NEAREST_EXACT)
        railing = torch.from_numpy(array)[None, None].to(wall.device).bool()
    return (wall | railing)[0, 0].detach().cpu().numpy(), wall[0, 0].detach().cpu().numpy()
