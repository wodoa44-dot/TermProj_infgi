"""Refresh the three static demo predictions only after a validated promotion.

Original photos, masks, historical metrics, a baseline manifest and the previous
standalone HTML are preserved. This is developer packaging, not browser CNN.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from PIL import Image

from .recognition_service import DIRECTORY,validated_profile
from .rotation_wall import compute_rotation_evidence,decode_rotation
from .inference import build_sample,ROOM_NAMES,ICON_NAMES,model_metadata
from .evaluate import load_ground_truth,confusion_matrix_checked,metrics_from_confusion,sha256_file
from .geometry_cleanup import cleanup_sample

ROOT=Path(__file__).resolve().parents[1]


def main():
    profile,reason=validated_profile()
    if profile is None:raise ValueError(reason)
    directory=DIRECTORY;manifest=ROOT/"dist/data/floorplans.json"
    backup=ROOT/"dist/data/floorplans_baseline.json"
    if not backup.exists():shutil.copyfile(manifest,backup)
    baseline_html=ROOT/"RoomPlannerBaseline.html"
    if not baseline_html.exists():shutil.copyfile(ROOT/"RoomPlanner.html",baseline_html)
    old=json.loads(backup.read_text());updated=[];evaluations=[];parameters=profile["profile"]
    destination=ROOT/"dist/data/floorplan_refined";destination.mkdir(exist_ok=True)
    for original in old["samples"]:
        identifier=original["id"];folder=ROOT/"floorplan_backend/samples"/identifier
        evidence=compute_rotation_evidence(folder/"F1_scaled.png",max_side=parameters["max_side"])
        result=decode_rotation(evidence,wall_alpha=parameters["wall_alpha"],door_bias=parameters["door_bias"])
        sample=build_sample(result,sample_id=identifier,image_url=original["image"],name=original["name"])
        sample,geometry_report=cleanup_sample(sample)
        sample["provenance"]=original["provenance"]
        sample["geometrySource"]="Official CubiCasa CNN with validated four-view Wall consensus and Door score adjustment"
        sample["note"]="Precomputed four-view Wall consensus and fixed Door score adjustment. Review detected geometry and set a measured scale. Historical baseline and unchanged original photos are retained."
        width,height=result["image"].size;truth=load_ground_truth(folder/"model.svg",height,width)
        metrics={head:metrics_from_confusion(confusion_matrix_checked(truth[i],result[field],len(names)),names)
                 for i,(head,field,names) in enumerate((("rooms","room_mask",ROOM_NAMES),("icons","icon_mask",ICON_NAMES)))}
        sample["historicalBaselineEvaluation"]=original.get("evaluation")
        sample["evaluation"]={"roomMeanIoU":metrics["rooms"]["meanIoU"],"iconMeanIoU":metrics["icons"]["meanIoU"],"reference":"Original official SVG; refreshed profile smoke test, not the independent test subset"}
        sample["masks"]={}
        mask_artifacts={}
        for head,field in (("rooms","room_mask"),("icons","icon_mask")):
            name=f"{identifier}_{head}.png";target=destination/name;Image.fromarray(result[field]).save(target)
            sample["masks"][head]="data/floorplan_refined/"+name
            mask_artifacts[head]={"path":target.relative_to(ROOT).as_posix(),"sha256":sha256_file(target),"bytes":target.stat().st_size}
        updated.append(sample);evaluations.append({"id":identifier,"imageSha256":sha256_file(folder/"F1_scaled.png"),"imageBytes":(folder/"F1_scaled.png").stat().st_size,
            "annotationSha256":sha256_file(folder/"model.svg"),"annotationBytes":(folder/"model.svg").stat().st_size,
            "artifacts":mask_artifacts,"geometryCleanup":geometry_report,"rooms":metrics["rooms"],"icons":metrics["icons"]})
        print("Refreshed actual static prediction: "+identifier,flush=True);del evidence,result,truth
    model={**old["model"],"status":"precomputed","recognitionMethod":"Four-view Wall consensus and development-selected Door score adjustment",
        "recognitionProfile":parameters,"note":"Unchanged official CNN weights; post-inference profile validated on a separate fixed test subset. Physical scale and geometry still require review."}
    manifest.write_text(json.dumps({**old,"model":model,"samples":updated},indent=2)+"\n",encoding="utf-8",newline="\n")
    report={"profile":parameters,"productionProfileSha256":sha256_file(directory/"production_profile.json"),
        "baselineManifestSha256":sha256_file(backup),"refreshedManifestSha256":sha256_file(manifest),"baselineHtmlSha256":sha256_file(baseline_html),
        "scope":"Three real original demo images; original photos/masks/evaluations preserved. Independent performance uses the separate paired test20.","samples":evaluations}
    (directory/"demo_refresh.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":main()
