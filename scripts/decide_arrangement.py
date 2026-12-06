"""Apply an explicit adaptive application policy to measured common-oracle data.

The original benchmark gate and failed 2% detour target are preserved. This
separate policy is frozen after development and before any held-out outputs.
Rescoring performs no search, prediction, geometry change or extra measurement.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decide(directory,policy_path):
    directory,policy_path=Path(directory),Path(policy_path)
    policy,summary,comparison=read(policy_path),read(directory/"summary.json"),read(directory/"comparison.json")
    for key in ("candidateSourceSha256","baselineSourceSha256","protocolSha256","casesSha256"):
        if policy[key]!=comparison[key]:raise ValueError("The frozen application policy measures a different source or task set")
    if summary["bindings"]["comparisonSha256"]!=sha(directory/"comparison.json"):
        raise ValueError("Measured summary and paired execution do not match")
    if sha(ROOT/policy["developmentSummary"])!=policy["developmentSummarySha256"]:
        raise ValueError("Development evidence used to freeze this policy changed")
    b,a=summary["aggregate"]["baseline"],summary["aggregate"]["candidate"]
    checks={key:value for key,value in summary["promotion"]["conditions"].items() if key!="matchedDoorPairMeanDetourRelativeImprovementAtLeast"}
    gain=a["meanMinimumDoorApproachCoverage"]-b["meanMinimumDoorApproachCoverage"]
    checks.update({
        "matchedDoorDetourNonIncreasing":a["matchedDoorMeanDetour"] is not None and b["matchedDoorMeanDetour"] is not None and a["matchedDoorMeanDetour"]<=b["matchedDoorMeanDetour"]+1e-12,
        "doorApproachCoverageGain":gain>=policy["minimumDoorApproachCoverageGain"],
        "defaultFeasibleCompletionNonLower":a["firstReturnedFeasibleCompletion"]>=b["firstReturnedFeasibleCompletion"]-1e-12,
        "noFixedDoorPairsLost":summary["delta"]["doorPairsLost"]==0})
    return {"schemaVersion":1,"partition":summary["partition"],"generatedAtUtc":datetime.now(timezone.utc).isoformat(),
        "policySha256":sha(policy_path),"summarySha256":sha(directory/"summary.json"),"comparisonSha256":sha(directory/"comparison.json"),
        "decisionScriptSha256":hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
        "originalBenchmarkGate":summary["promotion"],"eligible":all(checks.values()),"conditions":checks,
        "observedDoorApproachCoverageGain":gain,
        "scope":"Adaptive application-usefulness policy frozen after development and before held-out outputs. Original benchmark failure remains explicit; this is not a claim that its 2% criterion passed."}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--policy",type=Path,default=ROOT/"docs/arrangement_improvement/decision_policy.json")
    args=parser.parse_args();path=args.directory/"application_decision.json"
    if path.exists():raise FileExistsError("Application decision is frozen; use a new output path")
    result=decide(args.directory,args.policy)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
