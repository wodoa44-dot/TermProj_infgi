"""Embed actual paired placements and independent checks in one offline report."""
from copy import deepcopy
import json
from pathlib import Path
from shapely.ops import unary_union
from floorplan_backend.graph_planner_integration.geometry import feature_shape,features
from floorplan_backend.graph_planner_integration.benchmark import verify
from floorplan_backend.graph_planner_integration.samples import STUDY,DEST
from floorplan_backend.wall_graph_integration.study import ROOT,read,write,sha,utc
from floorplan_backend.junction_repair.report import uri
from PIL import Image
import numpy as np


def build():
    verify();samples=read(DEST)["samples"];cases=read(STUDY/"cases.json")["real3"]
    results=read(STUDY/"results.json");runs=read(STUDY/"raw_runs.json")["rows"];rows=[]
    for sample,case in zip(samples,cases):
        values=[]
        for run in [r for r in runs if r["caseId"]==sample["id"]]:
            proof=next(r for r in results["rows"] if (r["caseId"],r["arm"],r["seed"])==(run["caseId"],run["arm"],run["seed"]))
            values.append({"arm":run["arm"],"seed":run["seed"],"runtimeMs":run["runtimeMs"],
                "alternatives":(run.get("result") or {}).get("alternatives",[]),"checks":proof["checks"]})
        before=unary_union([feature_shape(w) for w in sample["wallGeometryVersions"]["refined_mask"]["walls"] if w.get("classId")==2])
        after=unary_union([feature_shape(w) for w in sample["walls"] if w.get("classId")==2])
        rows.append({"id":sample["id"],"image":uri(np.asarray(Image.open(ROOT/"dist"/sample["image"]).convert("RGB")),"image"),
            "imageSha256":sample["imageSha256"],"plans":case["plans"],"graph":sample["wallGraph"],"runs":values,
            "calibration":case["calibration"],"furniture":case["furniture"],
            "addedGraphObstacles":features(after.difference(before),"graph-addition"),"graphConstraints":sample["graphConstraints"]})
    payload={"cases":rows,"aggregate":results["aggregate"],
        "regression":[{k:r[k] for k in ["caseId","seed","returned","checks","ok"]} for r in results["constraintRegression"]],
        "resultsSha256":sha(STUDY/"results.json"),"protocolSha256":sha(STUDY/"protocol.json"),
        "runtime":read(STUDY/"runtime_validation.json"),"generatedAtUtc":results["generatedAtUtc"]}
    template=(ROOT/"scripts/graph_planner_comparison_template.html").read_text()
    if template.count("__LAYOUT_DATA__")!=1:raise ValueError("Invalid report placeholder")
    page=template.replace("__LAYOUT_DATA__",json.dumps(payload,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    destination=ROOT/"RoomPlannerGraphComparison.html";destination.write_text(page)
    write(STUDY/"comparison_build.json",{"builtAtUtc":utc(),"htmlSha256":sha(destination),"bytes":destination.stat().st_size,
        "resultsSha256":sha(STUDY/"results.json"),"templateSha256":sha(ROOT/"scripts/graph_planner_comparison_template.html"),
        "builderSha256":sha(__file__),"caseCount":3,"measuredRuns":27,"visualArms":3,
        "embeddedPlacementAlternatives":sum(len(r["alternatives"]) for c in rows for r in c["runs"]),
        "browserModelInference":False,"runtimeAssetRequests":0,"actualGeometryAndPaths":True})
    print({"html":destination.name,"bytes":destination.stat().st_size,"sha256":sha(destination)},flush=True)


if __name__=="__main__":build()
