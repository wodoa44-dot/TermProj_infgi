"""Recompute paired arrangement summaries from fixed-reference oracle records.

No optimizer, neural model or oracle is rerun. The original decision rule is
checked independently of any later adaptive application-deployment policy.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime
from pathlib import Path
import statistics

import pytest

ROOT=Path(__file__).resolve().parents[1]
METADATA=ROOT/"docs/arrangement_improvement"


def read(path):return json.loads(path.read_text(encoding="utf-8"))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def average(values):
    defined=[value for value in values if value is not None]
    return sum(defined)/len(defined) if defined else None


def instant(value):return datetime.fromisoformat(value.replace("Z","+00:00"))


@pytest.mark.parametrize("folder",["development_v2","holdout"])
def test_actual_arrangement_summary_is_recomputable_and_uses_every_request(folder):
    directory=METADATA/folder
    if not (directory/"summary.json").is_file():pytest.skip(f"Actual {folder} result not produced yet")
    summary,comparison,oracle=(read(directory/name) for name in ("summary.json","comparison.json","oracle.json"))
    protocol=read(METADATA/"protocol.json");partition=comparison["partition"]
    cases={c["id"]:c for c in read(METADATA/"cases.json")["cases"] if c["partition"]==partition}
    expected={(identifier,seed) for identifier in cases for seed in protocol["seeds"]}
    assert summary["bindings"]["oracleSha256"]==digest(directory/"oracle.json")
    assert oracle["comparisonSha256"]==summary["bindings"]["comparisonSha256"]==digest(directory/"comparison.json")
    assert oracle["protocolSha256"]==comparison["protocolSha256"]==digest(METADATA/"protocol.json")
    assert oracle["casesSha256"]==comparison["casesSha256"]==digest(METADATA/"cases.json")
    raw={method:read(directory/(method+".json")) for method in ("baseline","candidate")}
    grouped={}
    for method in raw:
        assert digest(directory/(method+".json"))==oracle["rawReportsSha256"][method]==comparison["methodResults"][method]["sha256"]
        records=[r for r in oracle["runs"] if r["method"]==method]
        assert len(records)==len(expected)
        grouped[method]={(r["caseId"],r["seed"]):r for r in records}
        assert set(grouped[method])==expected
        raw_by_key={(r["caseId"],r["seed"]):r for r in raw[method]["runs"]}
        assert set(raw_by_key)==expected and len(raw[method]["runs"])==len(expected)
        for key,row in grouped[method].items():
            requested=len(cases[key[0]]["furniture"])
            alternatives=raw_by_key[key].get("result",{}).get("alternatives",[])
            assert len(row["alternatives"])==len(alternatives)
            for checked,actual in zip(row["alternatives"],alternatives):
                assert checked["placed"]==len(actual["items"]) and checked["requested"]==requested
                served={task["itemId"] for task in checked["serviceTasks"] if task["reached"]}
                doors=all(task["reached"] for task in checked["doorTasks"])
                feasible=len(served) if not checked["geometryErrors"] and not checked["displayedRouteErrors"] and doors else 0
                assert checked["feasiblePlaced"]==feasible
                assert checked["feasibleCompletion"]==pytest.approx(feasible/requested)
                assert checked["allDoorTasksPreserved"]==doors
                if checked["minRouteClearanceM"] is not None:
                    assert checked["minRouteClearanceM"]>=protocol["walkwayM"]-1e-7
            assert row["bestFeasiblePlaced"]==max((a["feasiblePlaced"] for a in row["alternatives"] if a["geometryValid"]),default=0)
            assert row["bestPlaced"]==max((a["placed"] for a in row["alternatives"] if a["geometryValid"]),default=0)
            if row["representativeIndex"] is not None:assert row["representative"]==row["alternatives"][row["representativeIndex"]]
        values=list(grouped[method].values());aggregate=summary["aggregate"][method]
        assert aggregate["caseSeedRuns"]==len(expected)
        assert aggregate["meanBestFeasibleCompletion"]==pytest.approx(average([r["bestFeasiblePlaced"]/len(cases[r["caseId"]]["furniture"]) for r in values]))
        assert aggregate["meanBestNominalCompletion"]==pytest.approx(average([r["bestPlaced"]/len(cases[r["caseId"]]["furniture"]) for r in values]))
        assert aggregate["meanDistinctFeasibleAlternatives"]==pytest.approx(average([r["distinctFeasibleAlternatives"] for r in values]))
        assert aggregate["firstReturnedFeasibleCompletion"]==pytest.approx(average([(r.get("firstReturned") or {}).get("feasibleCompletion",0) for r in values]))
        alternatives_checked=[a for r in values for a in r["alternatives"]]
        assert aggregate["geometryErrors"]==sum(len(a["geometryErrors"]) for a in alternatives_checked)
        assert aggregate["displayedRouteErrors"]==sum(len(a["displayedRouteErrors"]) for a in alternatives_checked)
        for field,summary_field,predicate in (
            ("doorReachability","representativeDoorReachability",lambda ref:bool(ref["doorPairs"])),
            ("servicePairReachability","representativeServicePairReachability",lambda ref:any(r["referenceIds"] for r in ref["serviceRequests"])),
            ("taskReachability","representativeTaskReachability",lambda ref:bool(ref["doorPairs"]) or any(r["referenceIds"] for r in ref["serviceRequests"])),
            ("serviceRequestCoverage","representativeServiceRequestCoverage",lambda ref:True),
        ):
            measured=[(r.get("representative") or {}).get(field,0) for r in values if predicate(cases[r["caseId"]]["reference"])]
            assert aggregate[summary_field]==pytest.approx(average(measured))
        eligible=[r for r in values if any(ref.get("kind")=="door" for ref in cases[r["caseId"]]["reference"]["references"])]
        assert aggregate["meanMinimumDoorApproachCoverage"]==pytest.approx(average([(r.get("representative") or {}).get("minApproachCoverage",0) for r in eligible]))
        assert aggregate["runtimeMedianMs"]==pytest.approx(statistics.median(r["runtimeMs"] for r in raw[method]["runs"] if r.get("runtimeMs") is not None))
        assert aggregate["runtimeMaxMs"]==pytest.approx(max(r["runtimeMs"] for r in raw[method]["runs"] if r.get("runtimeMs") is not None))
        for name,value in aggregate["meanWork"].items():
            expected_work=average([(r.get("work") or {}).get(name) for r in raw[method]["runs"]])
            if expected_work is None:assert value is None
            else:assert value==pytest.approx(expected_work)
    paired_means={method:[] for method in raw};lost=gained=regressions=raw_regressions=0
    for key in sorted(expected):
        before,after=(grouped[method][key] for method in raw)
        regressions+=after["bestFeasiblePlaced"]<before["bestFeasiblePlaced"]
        raw_regressions+=after["bestPlaced"]<before["bestPlaced"]
        maps={method:{t["id"]:t for t in (grouped[method][key].get("representative") or {}).get("doorTasks",[])} for method in raw}
        shared=[t["id"] for t in cases[key[0]]["reference"]["doorPairs"]]
        reached=lambda method,identifier:maps[method].get(identifier,{}).get("reached",False)
        matched=[identifier for identifier in shared if all(reached(method,identifier) for method in raw)]
        lost+=sum(reached("baseline",identifier) and not reached("candidate",identifier) for identifier in shared)
        gained+=sum(not reached("baseline",identifier) and reached("candidate",identifier) for identifier in shared)
        for method in raw:
            paired_means[method].append(average([maps[method][identifier]["stretch"] for identifier in matched]))
            for identifier in matched:assert maps[method][identifier]["stretch"]>=1-1e-10
        assert next(r for r in raw["baseline"]["runs"] if (r["caseId"],r["seed"])==key)["inputSha256"]==next(r for r in raw["candidate"]["runs"] if (r["caseId"],r["seed"])==key)["inputSha256"]
    baseline,candidate=(average(paired_means[method]) for method in raw)
    assert summary["aggregate"]["baseline"]["matchedDoorMeanDetour"]==pytest.approx(baseline)
    assert summary["aggregate"]["candidate"]["matchedDoorMeanDetour"]==pytest.approx(candidate)
    improvement=(baseline-candidate)/baseline
    assert summary["delta"]["matchedDoorDetourRelativeImprovement"]==pytest.approx(improvement)
    assert summary["delta"]["doorPairsLost"]==lost and summary["delta"]["doorPairsGained"]==gained
    assert summary["delta"]["feasiblePlacedRegressions"]==regressions
    assert summary["delta"]["rawPlacedRegressions"]==raw_regressions
    assert summary["promotion"]["conditions"]["matchedDoorPairMeanDetourRelativeImprovementAtLeast"]==(improvement>=.02)
    b,a=(summary["aggregate"][method] for method in raw)
    nonlower=lambda field:(a[field] is None and b[field] is None) or (a[field] is not None and b[field] is not None and a[field]>=b[field]-1e-12)
    expected_conditions={
        "allReturnedGeometryAndDisplayedRoutesValid":a["geometryErrors"]==a["displayedRouteErrors"]==0,
        "noCaseSeedFeasiblePlacedRegression":regressions==0,
        "aggregateCompletionNonLower":nonlower("meanBestFeasibleCompletion"),
        "aggregateDistinctFeasibleAlternativeCoverageNonLower":nonlower("meanDistinctFeasibleAlternatives"),
        "aggregateDoorAndServiceTaskReachabilityNonLower":all(nonlower(field) for field in ("representativeDoorReachability","representativeServiceRequestCoverage","representativeServicePairReachability","representativeTaskReachability")),
        "meanMinimumDoorApproachCoverageNonLower":nonlower("meanMinimumDoorApproachCoverage"),
        "matchedDoorPairMeanDetourRelativeImprovementAtLeast":improvement>=.02,
        "perOptimizerCallRuntimeLimitMs":not any(r.get("timedOut") or r.get("status")=="error" for r in raw["candidate"]["runs"]) and max(r["runtimeMs"] for r in raw["candidate"]["runs"])<=protocol["timeoutMs"],
    }
    assert summary["promotion"]["conditions"]==expected_conditions
    assert summary["promotion"]["eligible"]==all(summary["promotion"]["conditions"].values())
    if partition=="development":assert comparison["baselineInstrumentationEquivalence"]["allPassed"] is True


def test_adaptive_policy_is_bound_and_preserves_the_failed_original_development_gate():
    """A changed development goal must stay separate and precede held-out work."""
    policy,selection=(read(METADATA/name) for name in ("decision_policy.json","selection.json"))
    directory=METADATA/"development_v2"
    summary,comparison,decision=(read(directory/name) for name in ("summary.json","comparison.json","application_decision.json"))
    assert policy["developmentSummarySha256"]==selection["developmentSummarySha256"]==digest(directory/"summary.json")
    assert policy["developmentOriginalGatePassed"] is summary["promotion"]["eligible"] is False
    assert selection["eligibleUnderOriginalBenchmark"] is False
    assert selection["developmentComparisonSha256"]==digest(directory/"comparison.json")
    assert selection["developmentApplicationDecisionSha256"]==digest(directory/"application_decision.json")
    assert selection["decisionPolicySha256"]==decision["policySha256"]==digest(METADATA/"decision_policy.json")
    # Historical measurements remain bound to their exact archived source.
    assert policy["candidateSourceSha256"]==selection["selectedCandidateSha256"]==comparison["candidateSourceSha256"]==digest(ROOT/"dist/optimizer-before-access.js")
    for key in ("baselineSourceSha256","protocolSha256","casesSha256"):
        assert policy[key]==selection[key]==comparison[key]
    assert selection["options"]==comparison["options"]
    for relative,expected in selection["sourceSha256"].items():
        assert hashlib.sha256((ROOT/relative).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected
    assert instant(comparison["finishedAtUtc"])<=instant(summary["generatedAtUtc"])<=instant(policy["frozenAtUtc"])
    assert instant(policy["frozenAtUtc"])<=instant(decision["generatedAtUtc"])<=instant(selection["frozenAtUtc"])
    assert policy["minimumDoorApproachCoverageGain"]==.10
    assert all(policy[k] is True for k in ("requireDoorDetourNonIncreasing","requireDefaultFeasibleCompletionNonLower","requireNoFixedDoorPairsLost"))
    baseline=summary["aggregate"]["baseline"]["matchedDoorMeanDetour"]
    # An empty-room route is the shortest path on the same fixed physical grid.
    # This is a development-only ceiling, not a statement about unseen tasks.
    assert (baseline-1)/baseline<.02
    holdout=METADATA/"holdout/comparison.json"
    if holdout.is_file():
        recorded=read(holdout)
        assert instant(selection["frozenAtUtc"])<instant(recorded["startedAtUtc"])
        assert recorded["selection"]["selectionSha256"]==digest(METADATA/"selection.json")
        assert recorded["selection"]["developmentComparisonSha256"]==digest(directory/"comparison.json")
        assert recorded["candidateSourceSha256"]==selection["selectedCandidateSha256"]
        assert recorded["options"]==selection["options"]


@pytest.mark.parametrize("folder",["development_v2","holdout"])
def test_application_decision_recomputes_the_frozen_additional_guards(folder):
    """No original guard except the disclosed 2% target can disappear."""
    directory=METADATA/folder
    if not (directory/"application_decision.json").is_file():pytest.skip(f"Actual {folder} application decision not produced yet")
    summary,comparison,decision=(read(directory/name) for name in ("summary.json","comparison.json","application_decision.json"))
    policy=read(METADATA/"decision_policy.json")
    assert decision["summarySha256"]==digest(directory/"summary.json")
    assert decision["comparisonSha256"]==digest(directory/"comparison.json")
    assert decision["policySha256"]==digest(METADATA/"decision_policy.json")
    assert decision["decisionScriptSha256"]==hashlib.sha256((ROOT/"scripts/decide_arrangement.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert decision["originalBenchmarkGate"]==summary["promotion"]
    assert decision["partition"]==summary["partition"]==comparison["partition"]
    old=summary["promotion"]["conditions"]
    retained={key:value for key,value in old.items() if key!="matchedDoorPairMeanDetourRelativeImprovementAtLeast"}
    assert len(retained)==7
    before,after=(summary["aggregate"][arm] for arm in ("baseline","candidate"))
    gain=after["meanMinimumDoorApproachCoverage"]-before["meanMinimumDoorApproachCoverage"]
    expected={**retained,
        "matchedDoorDetourNonIncreasing":after["matchedDoorMeanDetour"]<=before["matchedDoorMeanDetour"]+1e-12,
        "doorApproachCoverageGain":gain>=.10,
        "defaultFeasibleCompletionNonLower":after["firstReturnedFeasibleCompletion"]>=before["firstReturnedFeasibleCompletion"]-1e-12,
        "noFixedDoorPairsLost":summary["delta"]["doorPairsLost"]==0}
    assert decision["observedDoorApproachCoverageGain"]==pytest.approx(gain)
    assert decision["conditions"]==expected and decision["eligible"]==all(expected.values())
