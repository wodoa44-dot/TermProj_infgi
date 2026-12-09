"""Predeclare a matched downstream experiment before reading placement outcomes."""
from copy import deepcopy
import argparse,json,subprocess
from pathlib import Path
import cv2,numpy as np
from .samples import STUDY,DEST
from ..wall_graph_integration.study import ROOT,WORK,read,write,sha,utc,protocol as graph_protocol
from scripts.operation_oracle import OperationOracle,prepare_reference,front_shape
from scripts.arrangement_oracle import item_shape

SOURCE=["floorplan_backend/graph_planner_integration/"+f for f in ["geometry.py","samples.py","benchmark.py"]]+[
    "scripts/run_graph_planner_benchmark.cjs","dist/optimizer.js","dist/usage-geometry.js","dist/floorplan-method.js",
    "scripts/operation_oracle.py","scripts/arrangement_oracle.py","scripts/compare_arrangements.cjs"]
ARMS=["current_v2","refined_mask","refined_graph"]
SEEDS=[2039,2040,2041]


def identifiers(plan):
    reserved={d["id"] for d in plan["doors"] if isinstance(d.get("id"),str) and d["id"].strip()};seen=set()
    for index,door in enumerate(plan["doors"]):
        value=door.get("id")
        if not isinstance(value,str) or not value.strip() or value in seen:
            base="door-"+str(index+1);value=base;suffix=0
            while value in reserved or value in seen:suffix+=1;value=base+"-"+str(suffix)
        door["id"]=value;seen.add(value)
    return plan


def verify():
    p=read(STUDY/"protocol.json")
    for key in ["sources","preserved"]:
        for name,digest in p[key].items():
            if sha(ROOT/name)!=digest:raise ValueError("Bound source/history changed: "+name)
    if sha(DEST)!=p["samplesSha256"]:raise ValueError("Planner sample manifest changed")
    graph_protocol();return p


def prepare():
    if (STUDY/"protocol.json").exists():raise ValueError("Preserve existing experiment protocol")
    source=read(ROOT/"docs/operation_space_improvement/cases.json")["cases"]
    known=[c for c in source if c["kind"].startswith("known_model")]
    samples=read(DEST)["samples"];cases=[]
    fields=["imageSize","rooms","walls","doors","windows","fixtures"]
    for request,sample in zip(known,samples):
        plans={}
        for arm in ARMS:
            plan={k:deepcopy(sample[k]) for k in fields};plan["walls"]=deepcopy(sample["wallGeometryVersions"][arm]["walls"])
            plans[arm]=identifiers(plan)
        nonwalls=lambda p:{k:v for k,v in p.items() if k!="walls"}
        assert all(nonwalls(p)==nonwalls(plans[ARMS[0]]) for p in plans.values())
        case={k:deepcopy(request[k]) for k in ["kind","calibration","furniture"]}
        case.update(id=sample["id"],plans=plans,reference=prepare_reference({**case,"plan":plans["refined_graph"]}))
        cases.append(case)
    regression_ids=["hinged-living","opposing-doors","reviewed-lock","impossible-front","invalid-locked-front"]
    regression=[deepcopy(c) for c in source if c["id"] in regression_ids]
    write(STUDY/"cases.json",{"real3":cases,"constraintRegression5":regression})
    tracked=subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines()
    p={"frozenAtUtc":utc(),"baseCommit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "sources":{f:sha(ROOT/f) for f in SOURCE},"preserved":{f:sha(ROOT/f) for f in tracked if f!="README.md"},
        "samplesSha256":sha(DEST),"casesSha256":sha(STUDY/"cases.json"),
        "graphResultsSha256":sha(ROOT/"docs/wall_graph_integration/results.json"),
        "pointWeightsSha256":sha(ROOT/"assets/wall_point_refinement/fusion_scaled_keep.npz"),
        "arms":ARMS,"seeds":SEEDS,"search":{"restarts":18,"walkwayM":.5,"candidateMode":"architectural","workerWallTimeCapSeconds":15},
        "realRequests":"Same original3 PNGs, preserved semantic non-wall geometry and known4 furniture requests; assumed10m image width, not measured physical scale. Hinges remain unreviewed.",
        "graphRule":"Union legacy contour obstacles with segmentation-width graph strips intersected with exact predicted class2 pixel cells, excluding1-work-pixel dilated predicted door/window masks. No truth input.",
        "comparison":"Existing v2 contour geometry vs same refined decoder masks without graph strips vs refined graph obstacles. Every non-wall polygon, request, front-use dimension, seed, search budget, engine and tolerance is fixed.",
        "oracle":"Independent GEOS0.10m full-footprint/swept-edge grid. One refined-graph reference per drawing, fixed across all arms; own-input checks also retained. Original SVG wall pixels are an additional diagnostic, never a placement input.",
        "constraintRegression":regression_ids,"regressionScope":"Actual existing reviewed-swing, front-use, lock and impossible cases; no fabricated real hinges. Unchanged engine,3 seeds each.",
        "selection":"No new training, threshold selection, model selection or post-test arm switching. Report all returned layouts, timeouts, missing items and independent failures. Release labels this bounded known-case integration rather than population superiority.",
        "defaultPagesPreserved":True}
    write(STUDY/"protocol.json",p);print({"preparedCases":len(cases),"regressionCases":len(regression),"expectedCalls":42},flush=True)


def original_wall_pixels(case,items,mask):
    ppm=case["calibration"]["pixelsPerMeter"];body=front=0;bad_bodies=bad_fronts=0
    for item in items:
        for shape,is_front in [(item_shape(item,ppm),False),(front_shape(item,ppm),True)]:
            if shape is None:continue
            raster=np.zeros(mask.shape,"uint8");cv2.fillPoly(raster,[np.rint(np.asarray(shape.exterior.coords)).astype("int32")],1)
            count=int(np.count_nonzero(raster&mask))
            if is_front:front+=count;bad_fronts+=count>0
            else:body+=count;bad_bodies+=count>0
    return {"bodyWallPixels":body,"frontWallPixels":front,"bodiesWithWallPixels":bad_bodies,"frontsWithWallPixels":bad_fronts}


def evaluate():
    frozen=verify();cases=read(STUDY/"cases.json");runs=read(STUDY/"raw_runs.json")
    manifest={r["id"]:r for r in read(ROOT/"docs/junction_repair/demo_truth_manifest.json")["rows"]}
    rows=[]
    for case in cases["real3"]:
        common={**case,"plan":case["plans"]["refined_graph"]};oracle=OperationOracle(common)
        info=manifest[case["id"]]
        if sha(WORK/info["labels"])!=info["labelsSha256"]:raise ValueError("Changed SVG truth")
        with np.load(WORK/info["labels"],allow_pickle=False) as truth:mask=(truth["rooms"]==2).astype("uint8")
        for run in [r for r in runs["rows"] if r["caseId"]==case["id"]]:
            own={**case,"plan":case["plans"][run["arm"]]};own["reference"]=prepare_reference(own);own_oracle=OperationOracle(own)
            checks=[]
            for alternative in (run.get("result") or {}).get("alternatives",[]):
                check=oracle.assess(alternative);own_check=own_oracle.assess(alternative)
                checks.append({"objective":alternative["objective"],"placed":len(alternative["items"]),
                    "requested":len(case["furniture"]),"commonGraphOracle":check,"ownInputOracle":own_check,
                    "originalSvgWallDiagnostic":original_wall_pixels(case,alternative["items"],mask)})
            rows.append({"caseId":case["id"],"arm":run["arm"],"seed":run["seed"],"ok":run["ok"],"timedOut":run.get("timedOut",False),
                "runtimeMs":run.get("runtimeMs"),"checks":checks,"explanation":(run.get("result") or {}).get("explanation"),
                "unplaced":(run.get("result") or {}).get("unplaced",[])})
            print({"evaluated":case["id"],"arm":run["arm"],"seed":run["seed"],"returned":len(checks),
                "commonOperational":sum(c["commonGraphOracle"]["operationallyFeasible"] for c in checks)},flush=True)
    regression=[]
    for case in cases["constraintRegression5"]:
        oracle=OperationOracle(case)
        for run in [r for r in runs["rows"] if r["caseId"]==case["id"]]:
            checks=[oracle.assess(a) for a in (run.get("result") or {}).get("alternatives",[])]
            regression.append({"caseId":case["id"],"seed":run["seed"],"ok":run["ok"],"timedOut":run.get("timedOut",False),
                "returned":len(checks),"checks":checks,"result":run.get("result"),"runtimeMs":run.get("runtimeMs")})
    aggregate={}
    for arm in ARMS:
        subset=[r for r in rows if r["arm"]==arm];checks=[c for r in subset for c in r["checks"]]
        common=[c["commonGraphOracle"] for c in checks]
        aggregate[arm]={"calls":len(subset),"timeouts":sum(r["timedOut"] for r in subset),"returned":len(checks),
            "commonOperational":sum(c["operationallyFeasible"] for c in common),
            "ownInputOperational":sum(c["ownInputOracle"]["operationallyFeasible"] for c in checks),
            "placed":sum(c["placed"] for c in checks),"servedFronts":sum(c["servedFronts"] for c in common),
            "all4PlacedLayouts":sum(c["placed"]==c["requested"] for c in checks),
            "meanRuntimeMs":float(np.mean([r["runtimeMs"] for r in subset if r["runtimeMs"] is not None])),
            "commonGeometryViolations":sum(len(c["geometryErrors"])+len(c["legacyGeometryErrors"]) for c in common),
            "commonFrontViolations":sum(len(c["frontErrors"]) for c in common),
            "commonSwingViolations":sum(len(c["swingErrors"]) for c in common),
            "routeViolations":sum(len(c["routeErrors"]) for c in common),
            "svgBodiesWithWallPixels":sum(c["originalSvgWallDiagnostic"]["bodiesWithWallPixels"] for c in checks),
            "svgBodyWallPixels":sum(c["originalSvgWallDiagnostic"]["bodyWallPixels"] for c in checks)}
    result={"generatedAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),"casesSha256":sha(STUDY/"cases.json"),
        "rawRunsSha256":sha(STUDY/"raw_runs.json"),"aggregate":aggregate,"rows":rows,"constraintRegression":regression,
        "neuralWeightsChanged":False,"scope":frozen["comparison"],"realHingesInferred":False,
        "limitations":["Three reused diagnostic plans; assumed scale; no real-architecture/accessibility claim.",
            "SVG overlap is an original-resolution pixel diagnostic, not a complete GT furniture-layout benchmark.",
            "Synthetic reviewed-swing checks are separate from real plans with unknown hinges."]}
    write(STUDY/"results.json",result);verify();print({"aggregate":aggregate},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=["prepare","evaluate"]);a=parser.parse_args()
    prepare() if a.action=="prepare" else evaluate()
