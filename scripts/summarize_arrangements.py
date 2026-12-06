"""Summarize paired common-oracle measurements without comparing internal scores.

Every frozen case/seed remains in the completion and coverage denominator.
Door detours use only identically named pairs reached by both methods, with
missing/lost tasks reported and protected by separate coverage gates.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def mean(values):
    values=[v for v in values if v is not None]
    return sum(values)/len(values) if values else None


def summarize(directory,metadata):
    directory,metadata=Path(directory),Path(metadata)
    comparison=read(directory/"comparison.json");oracle=read(directory/"oracle.json")
    protocol=read(metadata/"protocol.json");case_file=read(metadata/"cases.json")
    if comparison["protocolSha256"]!=digest(metadata/"protocol.json") or comparison["casesSha256"]!=digest(metadata/"cases.json"):
        raise ValueError("Frozen protocol/cases no longer match the actual run")
    arms={name:read(directory/(name+".json")) for name in ("baseline","candidate")}
    for name,report in arms.items():
        if digest(directory/(name+".json"))!=comparison["methodResults"][name]["sha256"]:
            raise ValueError("Actual optimizer results changed")
    if oracle.get("protocolSha256")!=comparison["protocolSha256"] or oracle.get("casesSha256")!=comparison["casesSha256"] or oracle.get("comparisonSha256")!=digest(directory/"comparison.json"):
        raise ValueError("The common oracle does not bind this exact experiment")
    if any(oracle.get("rawReportsSha256",{}).get(name)!=digest(directory/(name+".json")) for name in arms):
        raise ValueError("The oracle evaluated different optimizer outputs")
    partition=comparison["partition"]
    cases={c["id"]:c for c in case_file["cases"] if c["partition"]==partition}
    expected={(identifier,seed) for identifier in cases for seed in protocol["seeds"]}
    rows_by_arm={name:[r for r in oracle["runs"] if r["method"]==name] for name in arms}
    if any(len(rows)!=len(expected) for rows in rows_by_arm.values()) or len(oracle["runs"])!=2*len(expected):
        raise ValueError("Duplicate or missing common-oracle rows are not permitted")
    indexed={name:{(r["caseId"],r["seed"]):r for r in rows} for name,rows in rows_by_arm.items()}
    if any(set(rows)!=expected or len(rows)!=len(expected) for rows in indexed.values()):
        raise ValueError("Every expected case/seed must be independently evaluated")
    pairs=[]
    for key in sorted(expected):
        before,after=(indexed[name][key] for name in arms)
        representative={name:indexed[name][key].get("representative") for name in arms}
        door_maps={name:{task["id"]:task for task in (value or {}).get("doorTasks",[])} for name,value in representative.items()}
        shared=[task["id"] for task in cases[key[0]]["reference"]["doorPairs"]]
        reached=lambda name,identifier:door_maps[name].get(identifier,{}).get("reached",False)
        matched=[identifier for identifier in shared if all(reached(name,identifier) for name in arms)]
        matched_means={name:mean([door_maps[name][identifier]["stretch"] for identifier in matched]) for name in arms}
        pairs.append({"caseId":key[0],"seed":key[1],"kind":cases[key[0]]["kind"],
            "baseline":before,"candidate":after,"matchedDoorPairs":len(matched),
            "matchedDoorMeanDetour":matched_means,
            "doorPairsLost":sum(reached("baseline",identifier) and not reached("candidate",identifier) for identifier in shared),
            "doorPairsGained":sum(not reached("baseline",identifier) and reached("candidate",identifier) for identifier in shared),
            "rawPlacedDelta":after["bestPlaced"]-before["bestPlaced"],
            "feasiblePlacedDelta":after["bestFeasiblePlaced"]-before["bestFeasiblePlaced"]})
    aggregate={}
    def measured(row,key,first=False):
        reference=cases[row["caseId"]]["reference"]
        if key=="doorReachability" and not reference["doorPairs"]:return None
        if key=="minApproachCoverage" and not any(r.get("kind")=="door" for r in reference["references"]):return None
        if key=="taskReachability" and not (reference["doorPairs"] or any(r["referenceIds"] for r in reference["serviceRequests"])):return None
        if key=="servicePairReachability" and not any(r["referenceIds"] for r in reference["serviceRequests"]):return None
        return (row.get("firstReturned" if first else "representative") or {}).get(key,0)
    for name,rows in indexed.items():
        values=list(rows.values());raw=arms[name]["runs"]
        all_alternatives=[a for row in values for a in row["alternatives"]]
        metrics={"caseSeedRuns":len(values),"returnedAlternatives":len(all_alternatives),
            "geometryErrors":sum(len(a["geometryErrors"]) for a in all_alternatives),
            "displayedRouteErrors":sum(len(a["displayedRouteErrors"]) for a in all_alternatives),
            "meanBestFeasibleCompletion":mean([r["bestFeasiblePlaced"]/len(cases[r["caseId"]]["furniture"]) for r in values]),
            "meanBestNominalCompletion":mean([r["bestPlaced"]/len(cases[r["caseId"]]["furniture"]) for r in values]),
            "meanDistinctFeasibleAlternatives":mean([r["distinctFeasibleAlternatives"] for r in values]),
            "representativeDoorReachability":mean([measured(r,"doorReachability") for r in values]),
            "representativeServiceRequestCoverage":mean([(r.get("representative") or {}).get("serviceRequestCoverage",0) for r in values]),
            "representativeServicePairReachability":mean([measured(r,"servicePairReachability") for r in values]),
            "representativeTaskReachability":mean([measured(r,"taskReachability") for r in values]),
            "meanMinimumDoorApproachCoverage":mean([measured(r,"minApproachCoverage") for r in values]),
            "matchedDoorMeanDetour":mean([p["matchedDoorMeanDetour"][name] for p in pairs]),
            "firstReturnedFeasibleCompletion":mean([(r.get("firstReturned") or {}).get("feasibleCompletion",0) for r in values]),
            "firstReturnedDoorReachability":mean([measured(r,"doorReachability",True) for r in values]),
            "runtimeMedianMs":statistics.median([r["runtimeMs"] for r in raw if r.get("runtimeMs") is not None]) if any(r.get("runtimeMs") is not None for r in raw) else None,
            "runtimeMaxMs":max((r["runtimeMs"] for r in raw if r.get("runtimeMs") is not None),default=None),
            "timeouts":sum(bool(r.get("timedOut")) for r in raw),"errors":sum(r.get("status")=="error" for r in raw),
            "meanWork":{key:mean([(r.get("work") or {}).get(key) for r in raw]) for key in ("candidateProbes","candidateTrials","navigationCalls","bfsExpansions","cacheHits")}}
        aggregate[name]=metrics
    b,a=aggregate["baseline"],aggregate["candidate"]
    relative=(b["matchedDoorMeanDetour"]-a["matchedDoorMeanDetour"])/b["matchedDoorMeanDetour"] if b["matchedDoorMeanDetour"] and a["matchedDoorMeanDetour"] is not None else None
    nonlower=lambda field:(a[field] is None and b[field] is None) or a[field] is not None and b[field] is not None and a[field]>=b[field]-1e-12
    conditions={"allReturnedGeometryAndDisplayedRoutesValid":a["geometryErrors"]==a["displayedRouteErrors"]==0,
        "noCaseSeedFeasiblePlacedRegression":all(p["feasiblePlacedDelta"]>=0 for p in pairs),
        "aggregateCompletionNonLower":nonlower("meanBestFeasibleCompletion"),
        "aggregateDistinctFeasibleAlternativeCoverageNonLower":nonlower("meanDistinctFeasibleAlternatives"),
        "aggregateDoorAndServiceTaskReachabilityNonLower":all(nonlower(k) for k in ("representativeDoorReachability","representativeServiceRequestCoverage","representativeServicePairReachability","representativeTaskReachability")),
        "meanMinimumDoorApproachCoverageNonLower":nonlower("meanMinimumDoorApproachCoverage"),
        "matchedDoorPairMeanDetourRelativeImprovementAtLeast":relative is not None and relative>=protocol["promotion"]["matchedDoorPairMeanDetourRelativeImprovementAtLeast"],
        "perOptimizerCallRuntimeLimitMs":a["timeouts"]==a["errors"]==0 and a["runtimeMaxMs"] is not None and a["runtimeMaxMs"]<=protocol["timeoutMs"]}
    return {"schemaVersion":1,"partition":partition,"generatedAtUtc":datetime.now(timezone.utc).isoformat(),
        "bindings":{"comparisonSha256":digest(directory/"comparison.json"),"oracleSha256":digest(directory/"oracle.json"),"protocolSha256":digest(metadata/"protocol.json"),"casesSha256":digest(metadata/"cases.json"),"summarizerSha256":hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()},
        "aggregate":aggregate,"delta":{"matchedDoorDetourRelativeImprovement":relative,"rawPlacedRegressions":sum(p["rawPlacedDelta"]<0 for p in pairs),"feasiblePlacedRegressions":sum(p["feasiblePlacedDelta"]<0 for p in pairs),"doorPairsLost":sum(p["doorPairsLost"] for p in pairs),"doorPairsGained":sum(p["doorPairsGained"] for p in pairs)},
        "promotion":{"eligible":all(conditions.values()),"conditions":conditions},"pairs":pairs,
        "scope":"Equal case-seed weights. Representative is independently selected best-of-returned, not the default UI layout. Detours compare same task IDs reached by both; task losses and every original request remain separately reported. No learned-quality or physical-safety claim."}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--directory",type=Path,required=True);parser.add_argument("--metadata",type=Path,default=ROOT/"docs/arrangement_improvement")
    args=parser.parse_args();destination=args.directory/"summary.json"
    if destination.exists():raise FileExistsError("Summary is frozen; choose a new explicit output directory")
    result=summarize(args.directory,args.metadata)
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({"aggregate":result["aggregate"],"delta":result["delta"],"promotion":result["promotion"]},indent=2))


if __name__=="__main__":main()
