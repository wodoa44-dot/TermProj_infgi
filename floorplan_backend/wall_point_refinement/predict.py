"""Fresh split-model inference using the public point weights and frozen v2 expert."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .model import SplitModel
from .study import ROOT,WORK,STUDY,read,load,sha,protocol
from ..adaptation_v2.artifacts import load as wall_load
from ..gate_learning.cache import acquire,to_device,apply_prediction,final_decode
from ..junction_repair.metrics import native_points


def make(device="cpu"):
    protocol()
    selection=read(STUDY/"selection.json")
    if selection["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed selection protocol")
    report=read(STUDY/(selection["selected"]["name"]+"_training.json"))
    if report["portableSha256"]!=selection["selected"]["portableSha256"]:raise ValueError("Changed selected point weights")
    return SplitModel(wall_load("anchored",device),load(selection["selected"]["name"],device)).eval()


def predict(image,device="cpu"):
    model=make(device)
    cache=acquire(image,device)
    with torch.inference_mode():output=model(to_device(cache,device))
    result=final_decode(apply_prediction(cache,model.geometry_prediction(output)),Image.open(image).convert("RGB"))
    return cache,output,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu");args=parser.parse_args()
    destination=args.output.resolve()
    if not destination.is_relative_to(WORK.resolve()):parser.error("Keep output under the isolated AIDC project parent")
    if destination.exists():parser.error("Preserve existing output; choose a new destination")
    cache,output,result=predict(args.image,args.device)
    probability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy()
    destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,rooms=result["room_mask"],icons=result["icon_mask"],probability=probability,
        junctionPoints128=native_points(output["junctionLogits"]))
    print({"output":str(destination),"workSize":cache["workSize"],"imageSha256":sha(args.image),
        "selectionSha256":sha(STUDY/"selection.json"),"wallExpert":"unchanged v2 anchored",
        "refinedPointsChangeWallDecoder":False})


if __name__=="__main__":main()
