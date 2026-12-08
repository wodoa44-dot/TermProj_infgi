"""Export exact native-head deltas without FP32 subtraction/addition roundoff.

FP32 offset roundoff can cross a TF32 quantization boundary during CUDA
convolution. Preserve the original FP32 exports and add lossless FP64 deltas.
The selected training checkpoint and all learned values remain unchanged.
"""
import numpy as np
import torch
from .study import ROOT,STUDY,RUNS,ASSETS,ARMS,read,write,sha,utc,protocol
from .model import make


def export():
    protocol()
    selection=read(STUDY/"selection.json")
    records={}
    for arm in ARMS:
        checkpoint=RUNS/arm/"selected.pt"
        if sha(checkpoint)!=selection["arms"][arm]["checkpointSha256"]:
            raise ValueError("Changed actual selected checkpoint")
        initial=make(arm,"cpu").state_dict()
        selected=torch.load(checkpoint,map_location="cpu",weights_only=True)["state"]
        arrays={}
        restored={name:value.clone() for name,value in initial.items()}
        for name,value in selected.items():
            if name.startswith("fusion."):
                arrays["replace::"+name]=value.numpy()
                restored[name]=value.clone()
            elif torch.any(value!=initial[name]):
                dtype=torch.float64 if value.is_floating_point() else torch.int64
                delta=value.to(dtype)-initial[name].to(dtype)
                arrays["offset::"+name]=delta.numpy()
                restored[name]=(initial[name].to(dtype)+delta).to(value.dtype)
        if not all(torch.equal(restored[name],value) for name,value in selected.items()):
            raise ValueError("Lossless export is not bitwise exact")
        path=ASSETS/(arm+"_lossless.npz")
        np.savez_compressed(path,**arrays)
        records[arm]={"portablePath":str(path.relative_to(ROOT)),"portableSha256":sha(path),
                      "portableBytes":path.stat().st_size,"checkpointSha256":sha(checkpoint),
                      "stateBitwiseExact":True,"stateMaxAbsoluteError":0.}
    result={"generatedAtUtc":utc(),"selectionSha256":sha(STUDY/"selection.json"),
        "modelSourceSha256":sha(ROOT/"floorplan_backend/single_model_ablation/model.py"),
        "sourceSha256":sha(__file__),"arms":records,
        "reason":"Float64 native-head differences exactly reconstruct selected FP32 weights; avoid TF32 amplification of one-ULP FP32 offset reconstruction.",
        "originalFp32ArchivesPreserved":True,"newTraining":False}
    write(ASSETS/"lossless_manifest.json",result)
    print(result)


if __name__=="__main__":
    export()
