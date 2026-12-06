"""Assess every repeated access-repair output with the unchanged GEOS oracle.

The extra per-item route export explains the oracle verdict; it does not relax
or replace its checks. All task/reference cells come from the frozen case file.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import numpy as np
import shapely
from shapely.geometry import LineString, Point

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.arrangement_oracle import Oracle, distinct, item_shape


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mean(values):
    values=[v for v in values if v is not None]
    return sum(values)/len(values) if values else None


def service_proofs(engine, alternative, reference):
    """Recover shortest reached item paths using the frozen oracle semantics."""
    items={i["id"]:i for i in alternative["items"]}
    solids=shapely.union_all([item_shape(i,engine.ppm) for i in items.values()])
    free=engine.free & ~shapely.intersects(solids,engine.squares)
    edges=engine.static_edges & ~shapely.intersects(solids,engine.edge_shapes)
    refs={r["id"]:r for r in reference["references"]}
    searches={key:engine.distances(ref["cells"],free,edges) for key,ref in refs.items()}
    limit=engine.radius*math.sqrt(2)+engine.step
    proofs=[]
    for request in reference["serviceRequests"]:
        identifier=request["itemId"];item=items.get(identifier)
        original=next(i for i in engine.case["furniture"] if i["id"]==identifier)
        room=engine.rooms.get(original.get("roomId"));candidates=[];near_distance=None
        if item is not None and room is not None:
            distances=shapely.distance(engine.points,item_shape(item,engine.ppm))
            inside=free & shapely.contains_properly(room,engine.squares)
            goals=np.flatnonzero(inside & (distances<=limit))
            nearest=[]
            for ref_id in request["referenceIds"]:
                distance,parent=searches[ref_id]
                reachable=goals[distance[goals]>=0]
                all_inside=np.flatnonzero(inside & (distance>=0))
                if len(all_inside):nearest.append(float(min(distances[all_inside]))/engine.ppm)
                if len(reachable):
                    goal=min(reachable,key=lambda node:(int(distance[node]),int(node)))
                    candidates.append((int(distance[goal]),ref_id,int(goal),parent))
            near_distance=min(nearest) if nearest else None
        proof={"itemId":identifier,"label":original.get("label",identifier),"roomId":original.get("roomId"),"returned":item is not None,"served":bool(candidates),"maxAnySideDistanceM":limit/engine.ppm,"nearestReachableCellDistanceM":near_distance,"points":[]}
        if candidates:
            length,ref_id,goal,parent=min(candidates,key=lambda row:row[:3]);nodes=[goal]
            while parent[nodes[-1]]!=nodes[-1]:nodes.append(int(parent[nodes[-1]]))
            points=[[float(engine.x[n]),float(engine.y[n])] for n in nodes[::-1]]
            line=LineString(points) if len(points)>1 else Point(points[0])
            all_solids=shapely.union_all([engine.solids,solids])
            clearance=2*min(line.distance(engine.allowed.boundary),line.distance(all_solids) if not all_solids.is_empty else math.inf)/engine.ppm
            proof.update(referenceId=ref_id,referenceKind=refs[ref_id]["kind"],points=points,distanceM=length*engine.step_m,clearanceM=clearance)
        proofs.append(proof)
    return proofs


def assess(engine,record):
    alternatives=(record.get("result") or {}).get("alternatives",[])
    checked=[engine.assess(a,engine.case["reference"]) for a in alternatives]
    requests={i["id"]:i for i in engine.case["furniture"]};unique=[]
    for index,(raw,result) in enumerate(zip(alternatives,checked)):
        result["serviceProofs"]=service_proofs(engine,raw,engine.case["reference"])
        reached={t["itemId"] for t in result["serviceTasks"] if t["reached"]}
        if reached!={p["itemId"] for p in result["serviceProofs"] if p["served"]}:raise ValueError("Route export disagrees with unchanged oracle service verdict")
        if result["physicallyFeasible"] and all(distinct(raw["items"],alternatives[j]["items"],requests,engine.ppm) for j in unique):unique.append(index)
    return {"caseId":record["caseId"],"seed":record["seed"],"method":record["method"],"alternatives":checked,"distinctFeasibleAlternatives":len(unique),
        "bestPlaced":max((a["placed"] for a in checked if a["geometryValid"]),default=0),"bestFeasiblePlaced":max((a["feasiblePlaced"] for a in checked),default=0),
        "firstFeasibleCompletion":checked[0]["feasibleCompletion"] if checked else 0}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--results-dir",type=Path,required=True);args=parser.parse_args();directory=args.results_dir
    if (directory/"oracle.json").exists() or (directory/"summary.json").exists():raise FileExistsError("Frozen results cannot be overwritten")
    comparison=read(directory/"comparison.json");protocol=read(ROOT/comparison["protocolPath"]);cases=read(ROOT/comparison["casesPath"])["cases"]
    if digest(ROOT/comparison["protocolPath"])!=comparison["protocolSha256"] or digest(ROOT/comparison["casesPath"])!=comparison["casesSha256"]:raise ValueError("Frozen protocol/cases changed")
    for name,expected in comparison["sourceSha256"].items():
        actual=hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if actual!=expected:raise ValueError("Bound evaluator/worker/oracle source changed: "+name)
    raw={arm:read(directory/(arm+".json")) for arm in ("baseline","candidate")}
    expected={(case["id"],seed) for case in cases for seed in protocol["fixedInputs"]["seeds"]}
    for arm,value in raw.items():
        if digest(directory/(arm+".json"))!=comparison["methodResults"][arm]["sha256"]:raise ValueError("Raw method bytes changed")
        if len(value["runs"])!=len(expected) or {(r["caseId"],r["seed"]) for r in value["runs"]}!=expected:raise ValueError("Missing/duplicate planned run")
    rows=[]
    for case in cases:
        engine=Oracle(case)
        for seed in protocol["fixedInputs"]["seeds"]:
            pair={arm:next(r for r in raw[arm]["runs"] if (r["caseId"],r["seed"])==(case["id"],seed)) for arm in raw}
            if pair["baseline"]["inputSha256"]!=pair["candidate"]["inputSha256"] or pair["baseline"]["options"]!=pair["candidate"]["options"]:raise ValueError("Paired inputs/options differ")
            for arm in raw:rows.append(assess(engine,pair[arm]))
            print(f"Independent access and routes: {case['id']} seed {seed}",flush=True)
    oracle={"schemaVersion":1,"comparisonSha256":digest(directory/"comparison.json"),"protocolSha256":comparison["protocolSha256"],"casesSha256":comparison["casesSha256"],"oracleSourceSha256":protocol["oracleSha256"],"runs":rows}
    (directory/"oracle.json").write_text(json.dumps(oracle,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    aggregate={};grouped={arm:{(r["caseId"],r["seed"]):r for r in rows if r["method"]==arm} for arm in raw}
    for arm in raw:
        results=list(grouped[arm].values());alternatives=[a for r in results for a in r["alternatives"]];timed=raw[arm]["runs"]
        aggregate[arm]={"runs":len(results),"returnedAlternatives":len(alternatives),"physicallyFeasibleAlternatives":sum(a["physicallyFeasible"] for a in alternatives),
            "accessFailedAlternatives":sum(any(p["returned"] and not p["served"] for p in a["serviceProofs"]) for a in alternatives),"returnedItems":sum(a["placed"] for a in alternatives),"independentlyServedItems":sum(a["feasiblePlaced"] for a in alternatives),"originalRequestsAcrossAlternatives":sum(a["requested"] for a in alternatives),
            "meanBestFeasibleCompletion":mean([r["bestFeasiblePlaced"]/len(next(c for c in cases if c["id"]==r["caseId"])["furniture"]) for r in results]),"meanDistinctFeasibleAlternatives":mean([r["distinctFeasibleAlternatives"] for r in results]),"firstReturnedFeasibleCompletion":mean([r["firstFeasibleCompletion"] for r in results]),
            "geometryErrors":sum(len(a["geometryErrors"]) for a in alternatives),"displayedRouteErrors":sum(len(a["displayedRouteErrors"]) for a in alternatives),"unreachedDoorTasks":sum(not task["reached"] for a in alternatives for task in a["doorTasks"]),"meanMinimumDoorApproachCoverage":mean([a["minApproachCoverage"] for a in alternatives]),
            "runtimeMedianMs":statistics.median(r["runtimeMs"] for r in timed if r["runtimeMs"] is not None),"runtimeMaxMs":max(r["runtimeMs"] or 0 for r in timed),"timeouts":sum(r["timedOut"] for r in timed),"executionErrors":sum(r["status"]=="error" for r in timed),"meanWork":{name:mean([(r.get("work") or {}).get(name) for r in timed]) for name in ("gridBuilds","candidateTrials","navigationCalls","bfsExpansions")}}
    a,b=aggregate["baseline"],aggregate["candidate"];target=[r for r in rows if r["method"]=="candidate" and r["caseId"]==protocol["target"]["caseId"]]
    regressions=[{"caseId":key[0],"seed":key[1]} for key in sorted(expected) if any(grouped["candidate"][key][field]<grouped["baseline"][key][field] for field in ("bestPlaced","bestFeasiblePlaced"))]
    conditions={"targetAllReturnedKeepFiveAndHaveIndependentAccess":len(target)==3 and all(len(r["alternatives"])>0 and all(v["placed"]==v["feasiblePlaced"]==5 and v["physicallyFeasible"] for v in r["alternatives"]) for r in target),"targetThreeCertifiedDistinctPerSeed":all(r["distinctFeasibleAlternatives"]==3 for r in target),"allReturnedFootprintsAndDisplayedRoutesValid":b["geometryErrors"]==b["displayedRouteErrors"]==0,"allReturnedItemsHaveIndependentAccess":b["accessFailedAlternatives"]==0,"allFixedDoorTasksPreserved":b["unreachedDoorTasks"]==0,"noBestPlacementCountRegression":not regressions,"distinctFeasibleCoverageNonLower":b["meanDistinctFeasibleAlternatives"]>=a["meanDistinctFeasibleAlternatives"]-1e-12,"firstReturnedUsableCompletionNonLower":b["firstReturnedFeasibleCompletion"]>=a["firstReturnedFeasibleCompletion"]-1e-12,"withinUnchangedRuntimeBound":b["timeouts"]==b["executionErrors"]==0 and b["runtimeMaxMs"]<=protocol["regression"]["timeoutMs"]}
    summary={"schemaVersion":1,"generatedAtUtc":datetime.now(timezone.utc).isoformat(),"scope":comparison["scope"],"bindings":{"comparisonSha256":digest(directory/"comparison.json"),"oracleSha256":digest(directory/"oracle.json"),"protocolSha256":comparison["protocolSha256"],"casesSha256":comparison["casesSha256"],"evaluatorSha256":hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()},"aggregate":aggregate,"targetRuns":[r for r in rows if r["caseId"]==protocol["target"]["caseId"]],"regressions":regressions,"conditions":conditions,"passed":all(conditions.values())}
    (directory/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"aggregate":aggregate,"conditions":conditions,"passed":summary["passed"]},indent=2))


if __name__=="__main__":main()
