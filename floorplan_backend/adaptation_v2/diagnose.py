"""Fixed-evidence contribution ablations on the three already-observed demos.

These scans are diagnostic development images, never an unseen test.
"""
import json
import numpy as np
import cv2
from PIL import Image
import torch
from skimage.morphology import skeletonize
from ..gate_learning.cache import acquire,to_device,apply_prediction,unpack_evidence,final_decode
from ..gate_learning.learned import load
from ..gate_learning.data import ROOT,WORK,STUDY as OLD_STUDY,read,write,geometry_targets,sha
from ..structure_metrics import assess_masks

STUDY=ROOT/"docs/adaptation_v2"
CACHE=WORK/"cache/adaptation_diagnosis"


def thickness(mask):
    return float(mask.sum()/max(1,skeletonize(mask.astype(bool)).sum()))


def measure(rooms,icons,truth,truth_icons,reference):
    result=assess_masks(rooms,icons,truth,truth_icons,reference["metadata"]["workSize"],reference)
    pred,actual=rooms==2,truth==2
    result.update(wallPrecision=int((pred&actual).sum())/max(1,int(pred.sum())),
                  wallRecall=int((pred&actual).sum())/max(1,int(actual.sum())),
                  wallWidthAreaOverSkeleton=thickness(pred))
    return result


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    joint,gate=load("joint","cuda"),load("gate","cuda")
    rows=[]
    for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
        path=ROOT/"dist"/sample["image"];target=CACHE/(sample["id"]+".pt")
        if target.exists():
            cached=torch.load(target,map_location="cpu",weights_only=True)
            assert cached["diagnosticImageSha256"]==sha(path)
        else:
            cached=acquire(path,"cuda");cached["diagnosticImageSha256"]=sha(path);torch.save(cached,target)
        evidence=unpack_evidence(cached["evidence"]);batch=to_device(cached,"cuda")
        with torch.no_grad():
            current=joint(batch);gate_only=gate(batch)
        dw=current["native"]["wallMargin"]-batch["initialNativeWallMargin"]
        dj=current["native"]["junctionLogits"]-batch["initialNativeJunctionLogits"]
        fw=current["wallLogits"]-batch["baseWallMargin"]-dw
        fj=current["junctionLogits"]-batch["baseJunctionLogits"]-dj
        anchor={"wallLogits":batch["baseWallMargin"],"junctionLogits":batch["baseJunctionLogits"]}
        variants={"pretrained":anchor,"v1_gate":gate_only,"v1_joint":current,
            "v1_native_only":{"wallLogits":anchor["wallLogits"]+dw,"junctionLogits":anchor["junctionLogits"]+dj},
            "v1_fusion_only":{"wallLogits":anchor["wallLogits"]+fw,"junctionLogits":anchor["junctionLogits"]+fj},
            "v1_wall_only":{"wallLogits":current["wallLogits"],"junctionLogits":anchor["junctionLogits"]},
            "v1_junction_only":{"wallLogits":anchor["wallLogits"],"junctionLogits":current["junctionLogits"]},
            "v1_no_wall_removal":{"wallLogits":torch.maximum(current["wallLogits"],anchor["wallLogits"]),"junctionLogits":current["junctionLogits"]}}
        truth=np.asarray(Image.open(ROOT/"dist/data/floorplan"/(sample["id"]+"_gt_rooms.png")))
        truth_icons=np.asarray(Image.open(ROOT/"dist/data/floorplan"/(sample["id"]+"_gt_icons.png")))
        image=Image.open(path).convert("RGB")
        before=unpack_evidence(cached["baselineDecoded"])["room_mask"]==2
        measurements={}
        for name,prediction in variants.items():
            raw=apply_prediction(cached,prediction);decoded=final_decode(raw,image)
            after=decoded["room_mask"]==2;actual=truth==2
            measurements[name]={"raw":measure(raw["room_mask"],raw["icon_mask"],truth,truth_icons,evidence),
                "final":measure(decoded["room_mask"],decoded["icon_mask"],truth,truth_icons,evidence),
                "editsVsPretrained":{"removedTrueWall":int((before&~after&actual).sum()),
                    "removedFalseWall":int((before&~after&~actual).sum()),
                    "addedTrueWall":int((~before&after&actual).sum()),"addedFalseWall":int((~before&after&~actual).sum())}}
            if name in ("pretrained","v1_joint"):
                np.savez_compressed(CACHE/(sample["id"]+"_"+name+".npz"),room_mask=decoded["room_mask"],icon_mask=decoded["icon_mask"])
        wm=cv2.resize((truth==2).astype(np.uint8),(cached["workSize"][1],cached["workSize"][0]),interpolation=cv2.INTER_NEAREST_EXACT)
        contributions={k:{"mean":float(v.mean()),"negativeFraction":float((v<0).float().mean()),
            "meanOnReferenceWall":float(v[batch["baseWallMargin"]>0].mean())} for k,v in (("nativeWallDelta",dw),("fusionWallDelta",fw))}
        rows.append({"id":sample["id"],"imageSha256":sha(path),"imageSize":list(image.size),"workSize":list(cached["workSize"]),
                     "truthWidthWorkPixels":thickness(wm),"contributions":contributions,"measurements":measurements})
        print(json.dumps({"id":sample["id"],"wallIoU":{k:round(v["final"]["wallIoU"],5) for k,v in measurements.items()},
                          "removedTrueWall":measurements["v1_joint"]["editsVsPretrained"]["removedTrueWall"]}),flush=True)
    widths=[]
    for sample in read(OLD_STUDY/"manifest.json")["samples"]:
        if sample["partition"]!="train":continue
        mask,_,_,_=geometry_targets(read(WORK/sample["annotation"]),sample["imageSize"])
        widths.append({"id":sample["id"],"imageSize":sample["imageSize"],"targetWidthPixels":thickness(mask)})
    write(STUDY/"diagnosis.json",{"scope":__doc__,"v1ManifestSha256":sha(OLD_STUDY/"manifest.json"),
        "v1ArtifactManifestSha256":sha(ROOT/"assets/gate_pilot/manifest.json"),"rows":rows,"v1TrainingTargetWidths":widths,
        "causalLimits":"Output ablations localize contributions on 3 development demos. Target/resolution causality needs controlled retraining."})


if __name__=="__main__":main()
