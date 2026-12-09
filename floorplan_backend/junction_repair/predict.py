"""Fresh image inference using committed repair weights; no private checkpoints."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from .study import ROOT,WORK,STUDY,read,sha,load
from .evaluate import mixed_model
from .inference import sparse_model,image_tensor,verified_lines,line_support,rescore,line_mask
from ..single_model_ablation.portable import extract
from ..single_model_ablation.model import raster
from ..gate_learning.cache import acquire,to_device,apply_prediction,final_decode


def predict(image,arm,device="cpu"):
    """Return the dense evidence, final structure and actual junction proposals."""
    selection=read(STUDY/"selection.json")
    if arm=="fusion_retained":
        model=load(arm,device);features=acquire(image,device)
        with torch.inference_mode():output=model(to_device(features,device))
        raw,_=raster(output,features,"fusion")
        decoded=final_decode(apply_prediction(features,output),Image.open(image).convert("RGB"))
        height,width=features["workSize"]
        final=cv2.resize(np.isin(decoded["room_mask"],(2,8)).astype("uint8"),
                         (width,height),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        return features,output,output,raw,final,None
    features=extract(image,"hawp_only",device)
    integrated=arm=="hawp_integrated"
    model=mixed_model(selection["mixedHeadArtifact"],device) if integrated else load("hawp_retained",device)
    settings=selection["decoderCalibration"]["repaired_hawp"]["selected"] if integrated else {
        "alpha":1.,"exponent":0.,"radius512":0}
    with torch.inference_mode():output=model(features)
    detector=sparse_model(model,device,settings["alpha"])
    lines,scores=verified_lines(detector,image_tensor(image,device),features["workSize"])
    support=line_support(output["lineLogits"].sigmoid(),lines,features["workSize"],settings["radius512"])
    adjusted=rescore(scores,support,settings["exponent"])
    final=line_mask(lines,adjusted,features["workSize"])
    raw,_=raster(output,features,"hawp_only")
    with torch.inference_mode():logits=detector.backbone.score[-1].heads[3](features["hawpFeatures"])
    proposal={"junctionLogits":logits[:,1:2]-logits[:,:1]}
    return features,output,proposal,raw,final,{"lines":lines,"mlpScores":scores,"scores":adjusted,
        "settings":settings,"selectedWeights":selection["mixedHeadArtifact"] if integrated else "hawp_retained"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("hawp_retained","hawp_integrated","fusion_retained"),required=True)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    destination=args.output.resolve()
    if not destination.is_relative_to(WORK.resolve()):
        parser.error("Output must remain under the isolated AIDC project directory")
    if destination.exists():parser.error("Preserve existing output; choose a new path")
    features,output,proposal,raw,final,lines=predict(args.image,args.arm,args.device)
    arrays={"raw":raw,"final":final,
        "probability":output["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy(),
        "proposalProbability":proposal["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()}
    if lines:arrays.update(lines=lines["lines"],mlpScores=lines["mlpScores"],scores=lines["scores"])
    destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,**arrays)
    print({"arm":args.arm,"workSize":features["workSize"],"imageSha256":sha(args.image),
           "output":str(destination),"selectionSha256":sha(STUDY/"selection.json"),
           "learnedJunctionUsedForSparseProposals":args.arm=="hawp_retained"})


if __name__=="__main__":
    main()
