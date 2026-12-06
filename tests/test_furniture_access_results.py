"""Independently audit the complete repeated furniture-access repair record."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import pytest

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/"docs/furniture_access_improvement"
RESULTS=DIRECTORY/"regression"
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_source_inputs_and_original_baseline_outputs_are_exact():
    protocol,selection,comparison=(read(path) for path in (DIRECTORY/"protocol.json",DIRECTORY/"selection.json",RESULTS/"comparison.json"))
    assert sha(ROOT/protocol["casesPath"])==protocol["casesSha256"]==comparison["casesSha256"]
    assert sha(ROOT/protocol["baselineSource"])==protocol["baselineSourceSha256"]==comparison["baselineSourceSha256"]
    assert sha(ROOT/"dist/optimizer-before-operation.js")==selection["candidateSourceSha256"]==comparison["candidateSourceSha256"]
    assert sha(ROOT/protocol["baselineHtml"])==protocol["baselineHtmlSha256"]
    assert sha(DIRECTORY/"selection.json")==comparison["selectionSha256"]
    for name,expected in comparison["sourceSha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected
    assert hashlib.sha256((ROOT/protocol["oraclePath"]).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==protocol["oracleSha256"]
    assert datetime.fromisoformat(selection["frozenAtUtc"])<datetime.fromisoformat(comparison["startedAtUtc"].replace("Z","+00:00"))
    old=[]
    for directory in ("development_v2","holdout"):old.extend(read(ROOT/"docs/arrangement_improvement"/directory/"candidate.json")["runs"])
    previous={(r["caseId"],r["seed"]):r for r in old}
    for row in read(RESULTS/"baseline.json")["runs"]:
        assert row["result"]==previous[row["caseId"],row["seed"]]["result"],"Rerun the exact published source, not an approximate baseline"


def test_all_raw_pairs_keep_complete_planned_inputs_and_request_dimensions():
    cases={c["id"]:c for c in read(ROOT/"docs/arrangement_improvement/cases.json")["cases"]}
    expected={(identifier,seed) for identifier in cases for seed in (2039,2040,2041)}
    raw={arm:read(RESULTS/(arm+".json")) for arm in ("baseline","candidate")}
    for arm,value in raw.items():
        assert len(value["runs"])==54 and {(r["caseId"],r["seed"]) for r in value["runs"]}==expected
        for row in value["runs"]:
            other=next(r for r in raw["candidate" if arm=="baseline" else "baseline"]["runs"] if (r["caseId"],r["seed"])==(row["caseId"],row["seed"]))
            assert row["inputSha256"]==other["inputSha256"] and row["options"]==other["options"]
            assert row["options"]["restarts"]==24 and row["options"]["maxCandidateTrials"]==20 and row["options"]["qualityCandidates"]==4 and row["options"]["walkwayM"]==.5
            requested={i["id"]:i for i in cases[row["caseId"]]["furniture"]}
            for alternative in row["result"]["alternatives"]:
                assert len({i["id"] for i in alternative["items"]})==len(alternative["items"])
                assert {i["id"] for i in alternative["items"]}|{i["id"] for i in alternative["unplaced"]}==set(requested)
                for item in alternative["items"]:
                    original=requested[item["id"]]
                    assert all(item.get(k)==original.get(k) for k in ("type","widthM","depthM","roomId"))
                    if original.get("locked"):assert all(item.get(k,0)==original.get(k,0) for k in ("x","y","rotation"))
                if arm=="candidate":
                    assert alternative["navigation"]["accessCertification"]["passed"] is True
                    assert alternative["navigation"]["gridStepM"]==pytest.approx(.1)
            if arm=="candidate":assert row["work"]["gridBuilds"]==2


def test_reported_complete_aggregates_recompute_from_every_independent_output():
    summary,oracle,comparison=(read(RESULTS/name) for name in ("summary.json","oracle.json","comparison.json"))
    assert summary["bindings"]["comparisonSha256"]==oracle["comparisonSha256"]==sha(RESULTS/"comparison.json")
    assert summary["bindings"]["oracleSha256"]==sha(RESULTS/"oracle.json")
    for arm in ("baseline","candidate"):
        assert sha(RESULTS/(arm+".json"))==comparison["methodResults"][arm]["sha256"]
        rows=[r for r in oracle["runs"] if r["method"]==arm];alts=[a for r in rows for a in r["alternatives"]];recorded=summary["aggregate"][arm]
        assert len(rows)==54 and len(alts)==162
        assert recorded["returnedItems"]==sum(a["placed"] for a in alts)==927
        assert recorded["originalRequestsAcrossAlternatives"]==sum(a["requested"] for a in alts)==936
        assert recorded["independentlyServedItems"]==sum(a["feasiblePlaced"] for a in alts)
        assert recorded["accessFailedAlternatives"]==sum(any(p["returned"] and not p["served"] for p in a["serviceProofs"]) for a in alts)
        assert recorded["physicallyFeasibleAlternatives"]==sum(a["physicallyFeasible"] for a in alts)
        assert recorded["geometryErrors"]==sum(len(a["geometryErrors"]) for a in alts)==0
        assert recorded["displayedRouteErrors"]==sum(len(a["displayedRouteErrors"]) for a in alts)==0
        assert recorded["unreachedDoorTasks"]==sum(not t["reached"] for a in alts for t in a["doorTasks"])==0
        assert recorded["meanDistinctFeasibleAlternatives"]==pytest.approx(sum(r["distinctFeasibleAlternatives"] for r in rows)/54)
        assert recorded["firstReturnedFeasibleCompletion"]==pytest.approx(sum(r["firstFeasibleCompletion"] for r in rows)/54)
        times=[r["runtimeMs"] for r in read(RESULTS/(arm+".json"))["runs"]]
        assert recorded["runtimeMedianMs"]==pytest.approx(statistics.median(times)) and recorded["runtimeMaxMs"]==pytest.approx(max(times))
    assert summary["aggregate"]["baseline"]["accessFailedAlternatives"]==2
    assert summary["aggregate"]["candidate"]["accessFailedAlternatives"]==0
    assert all(summary["conditions"].values()) and summary["passed"]


def test_every_exported_item_path_explains_its_independent_service_verdict():
    oracle=read(RESULTS/"oracle.json")
    for row in oracle["runs"]:
        for alternative in row["alternatives"]:
            reached={t["itemId"] for t in alternative["serviceTasks"] if t["reached"]}
            assert reached=={p["itemId"] for p in alternative["serviceProofs"] if p["served"]}
            for proof in alternative["serviceProofs"]:
                assert proof["maxAnySideDistanceM"]==pytest.approx(.25*math.sqrt(2)+.1)
                if proof["served"]:
                    assert proof["points"] and proof["returned"]
                    assert proof["nearestReachableCellDistanceM"]<=proof["maxAnySideDistanceM"]+1e-9
                    assert proof["clearanceM"]>=.5-1e-7
                    assert proof["referenceKind"] in ("door","room-access-fallback")
                else:assert proof["points"]==[],"A failed route must never be drawn as a zero-length success"


def test_repaired_target_is_independently_rechecked_without_app_validity_flags():
    from scripts.arrangement_oracle import Oracle
    case=next(c for c in read(ROOT/"docs/arrangement_improvement/cases.json")["cases"] if c["id"]=="actual-03")
    engine=Oracle(case);rows=[r for r in read(RESULTS/"candidate.json")["runs"] if r["caseId"]==case["id"]]
    assert len(rows)==3
    for row in rows:
        assert len(row["result"]["alternatives"])==3
        for alternative in row["result"]["alternatives"]:
            measured=engine.assess(alternative,case["reference"])
            assert measured["placed"]==measured["feasiblePlaced"]==5
            assert measured["physicallyFeasible"] and measured["allDoorTasksPreserved"]
