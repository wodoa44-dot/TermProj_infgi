"""Restore compact trained heads and run a genuinely single-model image path."""
import argparse
import numpy as np
from PIL import Image, ImageOps
import cv2
import torch
from ..gate_learning.data import ROOT, WORK, read, sha
from .model import make, raster


def load(arm, device="cpu"):
    selection=read(ROOT/"docs/single_model_ablation/selection.json")
    protocol=read(ROOT/"docs/single_model_ablation/protocol.json")
    source="floorplan_backend/single_model_ablation/model.py"
    if sha(ROOT/source)!=protocol["sources"][source]:
        raise ValueError("Changed native architecture")
    record=selection["arms"][arm]
    lossless_path=ROOT/"assets/single_model_ablation/lossless_manifest.json"
    if lossless_path.exists():
        lossless=read(lossless_path)
        if lossless["selectionSha256"]!=sha(ROOT/"docs/single_model_ablation/selection.json") or lossless["modelSourceSha256"]!=sha(ROOT/source):
            raise ValueError("Changed lossless-weight binding")
        record=lossless["arms"][arm]
    if arm in ("cnn_only","fusion"):
        base_path="floorplan_backend/weights/model_best_val_loss_var.pkl"
        if sha(ROOT/base_path)!=protocol["preservedSources"][base_path]:
            raise ValueError("Changed official CNN base checkpoint")
    path=ROOT/record["portablePath"]
    if sha(path)!=record["portableSha256"]:raise ValueError("Changed portable weights")
    model=make(arm,device)
    state=model.state_dict()
    with np.load(path,allow_pickle=False) as values:
        for key in values.files:
            operation,name=key.split("::",1)
            value=torch.from_numpy(values[key].copy()).to(device)
            if name not in state or tuple(value.shape)!=tuple(state[name].shape):
                raise ValueError("Incompatible compact tensor")
            if operation=="replace" and name.startswith("fusion."):
                state[name]=value
            elif operation=="offset":
                state[name]=(state[name].to(value.dtype)+value).to(state[name].dtype)
            else:raise ValueError("Unknown compact operation")
    model.load_state_dict(state,strict=True)
    return model.eval()


def extract(image_path, arm, device="cpu"):
    """No peer model, peer masks, gate or downloaded inference dependencies."""
    if arm=="cnn_only":
        from ..inference import load_model
        from ..rotation_wall import compute_rotation_evidence
        base=load_model(device=device);features=[]
        hook=base.relu3.register_forward_hook(lambda module,arguments,output:features.append(output.detach().clone()))
        try:
            evidence=compute_rotation_evidence(image_path,max_side=768,device=device)
        finally:hook.remove()
        if len(features)!=4:raise ValueError("Expected four CNN feature maps")
        size=evidence["inference"]["inputSize"]
        return {"workSize":(size["height"],size["width"]),"cubiFeatures":features}
    if arm=="hawp_only":
        from ..hawp_model import load_hawp
        image=ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        width,height=image.size;ratio=min(1,768/max(width,height))
        work=(max(64,int(round(height*ratio))),max(64,int(round(width*ratio))))
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        pixels=cv2.resize(gray,(512,512))
        tensor=torch.from_numpy(pixels.copy()).float()[None,None].to(device)/255
        base=load_hawp(device);features=[]
        hook=base.backbone.fc[-1].register_forward_hook(lambda module,arguments,output:features.append(output.detach().clone()))
        try:
            with torch.inference_mode():base.backbone(tensor)
        finally:hook.remove()
        if len(features)!=1:raise ValueError("Expected one HAWP final-stack map")
        return {"workSize":work,"hawpFeatures":features[0]}
    raise ValueError("Image extraction only supports strict single-model arms")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("cnn_only","hawp_only"),required=True)
    parser.add_argument("--image",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    from pathlib import Path
    destination=Path(args.output).resolve()
    if not destination.is_relative_to(WORK.resolve()):parser.error("Output must stay under the isolated parent workspace")
    model=load(args.arm,args.device);features=extract(args.image,args.arm,args.device)
    with torch.inference_mode():prediction=model(features)
    structure,wall=raster(prediction,features,args.arm)
    destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,structure=structure,wall=np.empty((0,0)) if wall is None else wall)
    print({"arm":args.arm,"output":str(destination),"workSize":features["workSize"],
           "wallAreaSupported":wall is not None,"peerModelUsed":False})
