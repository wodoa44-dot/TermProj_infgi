"""Restore selected-point reference arrays without changing historical reports."""
import argparse
import cv2,numpy as np,torch
from PIL import Image
from .study import ROOT,WORK,read,make,cached,V2,protocol,reference_decode
from ..wall_point_refinement.restore import run as restore_old_references,demo_labels
from ..adaptation_v2.diagnose import CACHE as DEMOS
from ..adaptation_v2.features import targets
from ..gate_learning.cache import to_device
from ..junction_repair.metrics import junctions


def selected_reference(row,cache,truth,model,folder,device):
    """Validate the same score before creating a missing private reference."""
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(row["id"]+"_fusion_scaled_keep.npz")
    with torch.inference_mode():output=model(to_device(cache,device))
    if junctions(output,truth)["native"]!=row["arms"]["fusion_scaled_keep"]["point"]["native"]:
        raise ValueError("Restored selected point score differs")
    probability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy()
    if path.exists():
        with np.load(path,allow_pickle=False) as previous:
            if not np.array_equal(previous["probability"],probability):raise ValueError("Preserve different point cache")
        return path,False
    result=reference_decode(cache,output,Image.open(WORK/row["imagePath"]).convert("RGB"))
    h,w=cache["workSize"]
    mask=cv2.resize(np.isin(result["room_mask"],(2,8)).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    np.savez_compressed(path,probability=probability,final=mask)
    return path,True


def run(device="cuda"):
    """Run after restoring fixed native data and both feature partitions."""
    protocol();restore_old_references(device);demos=demo_labels()
    samples={s["id"]:s for s in read(V2/"manifest.json")["samples"]}
    model=make(device).eval();old=read(ROOT/"docs/wall_point_refinement/results.json")
    for group,values in old["groups"].items():
        for row in values["rows"]:
            if group=="fixedTest20":sample=samples[row["id"]];cache=cached(sample)
            else:
                info=demos[row["id"]]
                sample={"partition":"diagnostic","labels":info["labels"],"labelsSha256":info["labelsSha256"],"imageSize":info["imageSize"]}
                cache=torch.load(DEMOS/(row["id"]+".pt"),map_location="cpu",weights_only=True)
            truth,_=targets(sample,cache,device="cpu",allow_test=group=="fixedTest20")
            path,created=selected_reference(row,cache,truth,model,WORK/"cache/wall_point_refinement"/group,device)
            print({"id":row["id"],"created":created,"historicalFilesWritten":0},flush=True)
    protocol()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--device",default="cuda")
    run(parser.parse_args().device)
