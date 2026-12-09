"""Rebuild missing private reference caches without rewriting historical reports."""
import argparse,io,zipfile
from pathlib import Path
import cv2,httpx,numpy as np,torch
from PIL import Image
from .study import ROOT,WORK,STUDY,read,sha,cached,V2
from ..adaptation_v2.source_data import VerifiedRangeReader,parse_labels
from ..adaptation_v2.features import targets
from ..adaptation_v2.artifacts import load as wall_load
from ..adaptation_v2.diagnose import CACHE as DEMOS
from ..gate_learning.cache import acquire,to_device
from ..junction_repair.evaluate import final_fusion
from ..junction_repair.study import load as repair_load
from ..junction_repair.metrics import junctions


def demo_labels():
    manifest=read(ROOT/"docs/junction_repair/demo_truth_manifest.json")
    missing=[r for r in manifest["rows"] if not (WORK/r["labels"]).exists() or not (WORK/r["svg"]).exists()]
    if missing:
        with httpx.Client(timeout=60,follow_redirects=True) as client:
            with zipfile.ZipFile(VerifiedRangeReader(client)) as archive:
                for row in missing:
                    svg=WORK/row["svg"];svg.parent.mkdir(parents=True,exist_ok=True)
                    data=archive.read(row["officialSvgMember"])
                    if svg.exists() and svg.read_bytes()!=data:raise ValueError("Preserve changed SVG")
                    if not svg.exists():svg.write_bytes(data)
                    masks,points=parse_labels(svg,tuple(row["imageSize"]))
                    path=WORK/row["labels"]
                    if not path.exists():np.savez_compressed(path,rooms=masks[0],icons=masks[1],points=np.asarray(points,np.float32).reshape(-1,3))
    for row in manifest["rows"]:
        if sha(WORK/row["svg"])!=row["svgSha256"] or sha(WORK/row["labels"])!=row["labelsSha256"]:raise ValueError("Restored SVG/labels differ")
    return {r["id"]:r for r in manifest["rows"]}


def reference_case(row,cache,truth,rooms,icons,folder,models,device):
    """Only missing private arrays are created; old JSON/HTML never changes."""
    image=Image.open(WORK/row["imagePath"]).convert("RGB");batch=to_device(cache,device)
    h,w=cache["workSize"];folder.mkdir(parents=True,exist_ok=True)
    for name,model in models.items():
        output=folder/(row["id"]+"_"+name+".npz")
        if output.exists():continue
        with torch.inference_mode():
            prediction=model(batch) if model is not None else {
                "wallLogits":cache["baseWallMargin"].to(device),"junctionLogits":cache["baseJunctionLogits"].to(device)}
        metric,mask=final_fusion(cache,prediction,image,rooms,icons,baseline=model is None)
        for key in ["wallIoU","centerline","junction"]:
            if abs(metric[key]-row["arms"][name]["final"][key])>1e-10:raise ValueError("Historical reference mismatch")
        if junctions(prediction,truth)["native"]!=row["arms"][name]["point"]["native"]:raise ValueError("Historical points mismatch")
        probability=prediction["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
        np.savez_compressed(output,final=mask,probability=probability)
    truth_path=folder/(row["id"]+"_truth.npz")
    if not truth_path.exists():
        structure=cv2.resize(np.isin(rooms,(2,8)).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        np.savez_compressed(truth_path,structure=structure,point=truth["shapeJunction"][0,0].numpy())


def run(device="cuda"):
    """Call after native data restoration and validation-only model selection."""
    demos=demo_labels()
    old=read(ROOT/"docs/junction_repair/results.json")
    samples={s["id"]:s for s in read(V2/"manifest.json")["samples"]}
    models={"pretrained_system":None,"current_v2":wall_load("anchored",device),"fusion_retained":repair_load("fusion_retained",device)}
    for group,values in old["groups"].items():
        for row in values["rows"]:
            if group=="fixedTest20":
                sample=samples[row["id"]];cache=cached(sample)
            else:
                path=DEMOS/(row["id"]+".pt")
                if not path.exists():
                    path.parent.mkdir(parents=True,exist_ok=True);torch.save(acquire(WORK/row["imagePath"],device),path)
                cache=torch.load(path,map_location="cpu",weights_only=True)
                info=demos[row["id"]];sample={"partition":"diagnostic","labels":info["labels"],"labelsSha256":info["labelsSha256"],"imageSize":info["imageSize"]}
            truth,(rooms,icons)=targets(sample,cache,device="cpu",allow_test=group=="fixedTest20")
            reference_case(row,cache,truth,rooms,icons,WORK/"cache/junction_repair"/group,models,device)
            print({"restoredReferences":row["id"],"historicalFilesWritten":0},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--device",default="cuda")
    run(parser.parse_args().device)
