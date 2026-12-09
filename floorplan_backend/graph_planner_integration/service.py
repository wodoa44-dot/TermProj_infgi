"""Actual frozen-model image inference followed by graph-aware obstacle export."""
import argparse
from pathlib import Path
from copy import deepcopy
from .geometry import MODEL_ID
from .samples import export_sample
from ..wall_graph_integration.predict import predict
from ..wall_graph_integration.study import ROOT,WORK,read,write,sha
from ..gate_learning.cache import unpack_evidence
from ..fragment_service import export_fragment


def analyze_graph(image_path,device="cpu"):
    cache,output,decoded,graph_input,reference=predict(image_path,device)
    evidence=unpack_evidence(cache["evidence"])
    before=export_fragment(evidence,reference)
    base=deepcopy(evidence["baselinePlan"])
    base["walls"]=[w for w in before["walls"] if w.get("classId")==2]+[
        deepcopy(w) for w in base["walls"] if w.get("classId")!=2]
    sample=export_sample(base,evidence,decoded)
    sample.update(id="uploaded",name="Analyzed floor plan",imageSha256=sha(image_path),manualGeometryEdits=False)
    model={"name":"CubiCasa CNN + HAWP + existing trained point head","modelId":MODEL_ID,
        "status":"live","newNeuralTrainingPerformed":False,"backbonesFrozen":True,
        "graphDrivesPlacementObstacles":True,"doorHingesInferred":False,"physicalScaleInferred":False,
        "pointWeightsSha256":sha(ROOT/"assets/wall_point_refinement/fusion_scaled_keep.npz"),
        "graphSelectionSha256":sha(ROOT/"docs/wall_graph_integration/selection.json")}
    return {"sample":sample,"model":model}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--device",default="cpu");args=parser.parse_args()
    destination=args.output.resolve()
    if not destination.is_relative_to(WORK.resolve()) or destination.suffix.lower()!=".json":parser.error("Use a new .json output below the isolated AIDC project parent")
    if destination.exists():parser.error("Preserve existing output")
    result=analyze_graph(args.image,args.device);write(destination,result)
    print({"output":str(destination),"walls":len(result["sample"]["walls"]),"graph":result["sample"]["graphConstraints"]})


if __name__=="__main__":main()
