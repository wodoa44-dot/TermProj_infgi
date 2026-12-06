"""Independently evaluate all three methods with the same operation-space truth."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.operation_oracle import OperationOracle

METHODS=("before","usage_grid","architectural")
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--results-dir",type=Path,required=True);args=parser.parse_args();directory=args.results_dir
    if (directory/"oracle.json").exists() or (directory/"summary.json").exists():raise FileExistsError("Frozen outputs cannot be overwritten")
    metadata=ROOT/"docs/operation_space_improvement";comparison=read(directory/"comparison.json");cases=read(metadata/"cases.json")["cases"]
    if sha(metadata/"cases.json")!=comparison["casesSha256"]:raise ValueError("Case bytes changed")
    for name,expected in comparison["sourceSha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=expected:raise ValueError("Frozen source changed: "+name)
    raw={method:read(directory/(method+".json"))["runs"] for method in METHODS};expected={(c["id"],s) for c in cases for s in (2039,2040,2041)}
    for method,rows in raw.items():
        if sha(directory/(method+".json"))!=comparison["methods"][method]["sha256"] or len(rows)!=len(expected) or {(r["caseId"],r["seed"]) for r in rows}!=expected:raise ValueError("Missing, duplicate or changed raw results")
    checks=[]
    for case in cases:
        engine=OperationOracle(case)
        for seed in (2039,2040,2041):
            source={method:next(r for r in raw[method] if (r["caseId"],r["seed"])==(case["id"],seed)) for method in METHODS}
            if len({r["inputSha256"] for r in source.values()})!=1:raise ValueError("Common input hashes differ")
            for method,row in source.items():
                alts=(row.get("result") or {}).get("alternatives",[]);measured=[engine.assess(alt) for alt in alts]
                checks.append({"caseId":case["id"],"seed":seed,"method":method,"alternatives":measured,"bestOperationalPlaced":max((a["operationalPlaced"] for a in measured),default=0),"bestPlaced":max((a["placed"] for a in measured),default=0),"operationalAlternatives":sum(a["operationallyFeasible"] for a in measured),"expectedBlocked":case["expectedBlocked"]})
            print(f"Independent operation checks: {case['id']} seed{seed}",flush=True)
    record={"schemaVersion":1,"comparisonSha256":sha(directory/"comparison.json"),"runs":checks};(directory/"oracle.json").write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    aggregate={}
    for method in METHODS:
        rows=[r for r in checks if r["method"]==method];alts=[a for r in rows for a in r["alternatives"]];timed=raw[method]
        requests=sum(len(next(c for c in cases if c["id"]==r["caseId"])["furniture"]) for r in rows)
        aggregate[method]={"caseSeedRuns":len(rows),"returnedAlternatives":len(alts),"operationallyFeasibleAlternatives":sum(a["operationallyFeasible"] for a in alts),"meanBestOperationalCompletion":sum(r["bestOperationalPlaced"]/len(next(c for c in cases if c["id"]==r["caseId"])["furniture"]) for r in rows)/len(rows),"bestReturnedItems":sum(r["bestPlaced"] for r in rows),"bestUsableItems":sum(r["bestOperationalPlaced"] for r in rows),"originalRequestsPerRun":requests,"legacyGeometryErrors":sum(len(a["legacyGeometryErrors"]) for a in alts),"swingErrors":sum(len(a["swingErrors"]) for a in alts),"frontErrors":sum(len(a["frontErrors"]) for a in alts),"openLeafGeometryErrors":sum(len(a["geometryErrors"]) for a in alts),"displayedRouteErrors":sum(len(a["routeErrors"]) for a in alts),"unreachedPlacedFronts":sum(a["placed"]-a["servedFronts"] for a in alts),"unreachedDoorTasks":sum(not t["reached"] for a in alts for t in a["doorTasks"]),"correctBlockedCases":sum(r["expectedBlocked"] and not r["alternatives"] for r in rows),"runtimeMedianMs":statistics.median(r["runtimeMs"] for r in timed if r["runtimeMs"] is not None),"runtimeMaxMs":max(r["runtimeMs"] or 0 for r in timed),"timeouts":sum(r["timedOut"] for r in timed),"executionErrors":sum(r["status"]=="error" for r in timed),"meanCandidateTrials":sum((r.get("work") or {}).get("candidateTrials",0) for r in timed)/len(timed),"architecturalPlacedItems":sum("boundary" in item.get("placementBasis","") for r in timed for a in (r.get("result") or {}).get("alternatives",[]) for item in a["items"])}
    for method in METHODS:
        selected=[a for row in checks if row["method"]==method for a in row["alternatives"]]
        for field in ("wallAlignmentErrorDeg","windowGapM","boundaryGapM"):
            values=[a[field] for a in selected if a[field] is not None];aggregate[method][field]=sum(values)/len(values) if values else None
        aggregate[method]["semanticPreferenceMatches"]=sum(a["semanticPreferenceMatches"] for a in selected)
        aggregate[method]["semanticPreferenceTargets"]=sum(a["semanticPreferenceTargets"] for a in selected)
    final=aggregate["architectural"];guards={"allReturnedLegacyGeometryValid":final["legacyGeometryErrors"]==0,"allReturnedSwingAndFrontZonesValid":final["swingErrors"]==final["frontErrors"]==final["openLeafGeometryErrors"]==0,"allReturnedFrontsAndDoorTasksReached":final["unreachedPlacedFronts"]==final["unreachedDoorTasks"]==0,"allDisplayedOpenLeafCorridorsValid":final["displayedRouteErrors"]==0,"noExecutionErrorsOrTimeouts":final["timeouts"]==final["executionErrors"]==0,"expectedInvalidOperationCasesRefused":final["correctBlockedCases"]==6,"nonblockedSyntheticTasksProduceUsableLayouts":all(row["bestOperationalPlaced"]>0 for row in checks if row["method"]=="architectural" and not row["expectedBlocked"] and next(c for c in cases if c["id"]==row["caseId"])["kind"]=="synthetic_measured_geometry")}
    summary={"schemaVersion":1,"generatedAtUtc":datetime.now(timezone.utc).isoformat(),"scope":comparison["scope"],"comparisonSha256":sha(directory/"comparison.json"),"oracleSha256":sha(directory/"oracle.json"),"aggregate":aggregate,"conditions":guards,"passed":all(guards.values()),"perRun":[{k:v for k,v in row.items() if k!="alternatives"} for row in checks]}
    (directory/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8",newline="\n");print(json.dumps({"aggregate":aggregate,"conditions":guards,"passed":summary["passed"]},indent=2))


if __name__=="__main__":main()
