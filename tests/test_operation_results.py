"""Audit every operation-space measurement without trusting app validity flags."""
from __future__ import annotations
from datetime import datetime
import hashlib,json,math,statistics
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from shapely.geometry import box
from scripts.operation_oracle import OperationOracle,sector_intersects

ROOT=Path(__file__).resolve().parents[1];META=ROOT/"docs/operation_space_improvement";RESULT=META/"comparison_v1";METHODS=("before","usage_grid","architectural")
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_operation_sources_inputs_and_complete_three_arm_pairs():
    selection,comparison=(read(path) for path in (META/"selection.json",RESULT/"comparison.json"));cases=read(META/"cases.json")["cases"]
    assert len(cases)==15 and sum(c["kind"]=="synthetic_measured_geometry" for c in cases)==12
    assert sha(META/"cases.json")==selection["casesSha256"]==comparison["casesSha256"]
    assert sha(ROOT/"dist/optimizer-before-operation.js")==selection["baselineSourceSha256"]==comparison["baselineSourceSha256"]
    assert sha(ROOT/"dist/optimizer.js")==selection["candidateSourceSha256"]==comparison["candidateSourceSha256"]
    assert sha(META/"methodology_revision.json")==selection["methodologyRevisionSha256"]
    for name,expected in comparison["sourceSha256"].items():assert hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected
    assert datetime.fromisoformat(selection["frozenAtUtc"])<datetime.fromisoformat(comparison["startedAtUtc"].replace("Z","+00:00"))
    expected={(c["id"],s) for c in cases for s in (2039,2040,2041)};hashes={}
    for method in METHODS:
        assert sha(RESULT/(method+".json"))==comparison["methods"][method]["sha256"]
        rows=read(RESULT/(method+".json"))["runs"];assert len(rows)==45 and {(r["caseId"],r["seed"]) for r in rows}==expected
        hashes[method]={(r["caseId"],r["seed"]):r["inputSha256"] for r in rows}
    assert hashes["before"]==hashes["usage_grid"]==hashes["architectural"]


def test_original_requests_usage_dimensions_locks_and_rotation_permissions_stay_fixed():
    cases={c["id"]:c for c in read(META/"cases.json")["cases"]}
    for method in METHODS:
        for row in read(RESULT/(method+".json"))["runs"]:
            requests={i["id"]:i for i in cases[row["caseId"]]["furniture"]};result=row["result"]
            assert result is not None and row["status"]=="ok"
            assert row["methodOptions"]["restarts"]==24 and row["methodOptions"]["walkwayM"]==.5
            for alternative in result["alternatives"]:
                assert len({i["id"] for i in alternative["items"]})==len(alternative["items"])
                assert {i["id"] for i in alternative["items"]}|{i["id"] for i in alternative["unplaced"]}==set(requests)
                for item in alternative["items"]:
                    original=requests[item["id"]]
                    assert all(item.get(k)==original.get(k) for k in ("widthM","depthM","type","usage"))
                    if original.get("roomId"):assert item["roomId"]==original["roomId"]
                    if original.get("locked") or original.get("allowRotation") is False:assert item["rotation"]==original["rotation"]
                    if original.get("locked"):assert item["x"]==original["x"] and item["y"]==original["y"]


def test_full_aggregates_recompute_with_refusals_and_every_returned_alternative():
    summary=read(RESULT/"summary.json");oracle=read(RESULT/"oracle.json");cases={c["id"]:c for c in read(META/"cases.json")["cases"]}
    assert summary["comparisonSha256"]==oracle["comparisonSha256"]==sha(RESULT/"comparison.json") and summary["oracleSha256"]==sha(RESULT/"oracle.json")
    for method in METHODS:
        rows=[r for r in oracle["runs"] if r["method"]==method];alts=[a for r in rows for a in r["alternatives"]];a=summary["aggregate"][method]
        assert a["returnedAlternatives"]==len(alts) and a["operationallyFeasibleAlternatives"]==sum(v["operationallyFeasible"] for v in alts)
        for result_key,field in (("legacyGeometryErrors","legacyGeometryErrors"),("swingErrors","swingErrors"),("frontErrors","frontErrors"),("displayedRouteErrors","routeErrors")):
            assert a[result_key]==sum(len(v[field]) for v in alts)
        assert a["unreachedPlacedFronts"]==sum(v["placed"]-v["servedFronts"] for v in alts)
        assert a["bestUsableItems"]==sum(r["bestOperationalPlaced"] for r in rows)
        assert a["originalRequestsPerRun"]==sum(len(cases[r["caseId"]]["furniture"]) for r in rows)==153
        assert a["meanBestOperationalCompletion"]==pytest.approx(sum(r["bestOperationalPlaced"]/len(cases[r["caseId"]]["furniture"]) for r in rows)/45)
        times=[r["runtimeMs"] for r in read(RESULT/(method+".json"))["runs"]]
        assert a["runtimeMedianMs"]==pytest.approx(statistics.median(times)) and a["runtimeMaxMs"]==pytest.approx(max(times))
    assert summary["aggregate"]["architectural"]["operationallyFeasibleAlternatives"]==117
    assert summary["aggregate"]["architectural"]["correctBlockedCases"]==6
    assert summary["passed"] and all(summary["conditions"].values())


def test_circular_sector_check_uses_analytic_radius_and_signed_wedge():
    door={"swing":{"reviewed":True,"hinge":[0,0],"closedTip":[1,0],"sweepDeg":90,"marginM":0,"thicknessM":.01}}
    assert sector_intersects(box(.700,.700,.705,.705),door)
    assert not sector_intersects(box(.71,.71,.8,.8),door)
    assert not sector_intersects(box(.3,-.4,.5,-.2),door)
    door["swing"]["sweepDeg"]=-90
    assert sector_intersects(box(.3,-.4,.5,-.2),door)
    assert not sector_intersects(box(.3,.2,.5,.4),door)


def test_independent_reassessment_of_representative_geometry_and_real_plan():
    cases={c["id"]:c for c in read(META/"cases.json")["cases"]};raw=read(RESULT/"architectural.json")["runs"]
    for identifier in ("hinged-living","room-hole","angled-bedroom","semantic-two-rooms","known-actual-03"):
        engine=OperationOracle(cases[identifier]);row=next(r for r in raw if r["caseId"]==identifier and r["seed"]==2039)
        assert len(row["result"]["alternatives"])==3
        for alternative in row["result"]["alternatives"]:
            actual=engine.assess(alternative);assert actual["operationallyFeasible"] and actual["operationalPlaced"]==len(cases[identifier]["furniture"])


def test_each_operational_scene_has_independently_distinct_matched_furniture():
    cases={c["id"]:c for c in read(META/"cases.json")["cases"]};raw=read(RESULT/"architectural.json")["runs"]
    for row in raw:
        case=cases[row["caseId"]];requests={i["id"]:i for i in case["furniture"]};ppm=case["calibration"]["pixelsPerMeter"];alts=row["result"]["alternatives"]
        def groups(items):
            result={}
            for item in items:
                original=requests[item["id"]]
                if original.get("locked"):continue
                key=(original["type"],original["widthM"],original["depthM"],original.get("roomId"),json.dumps(original.get("usage"),sort_keys=True))
                result.setdefault(key,[]).append(item)
            return result
        for index,left in enumerate(alts):
            for right in alts[:index]:
                first,second=groups(left["items"]),groups(right["items"]);distance=count=0
                if set(first)!=set(second) or any(len(first[k])!=len(second[k]) for k in first):continue
                for key,items in first.items():
                    cost=[]
                    for item in items:
                        period=360 if item.get("usage",{}).get("enabled") else 90 if item["widthM"]==item["depthM"] else 180
                        cost.append([math.dist([item["x"],item["y"]],[other["x"],other["y"]])/ppm+(.3 if min(abs((item["rotation"]-other["rotation"])%period),period-abs((item["rotation"]-other["rotation"])%period))>1e-7 else 0) for other in second[key]])
                    i,j=linear_sum_assignment(np.array(cost));distance+=sum(cost[x][y] for x,y in zip(i,j));count+=len(items)
                assert count and distance/count>=.3-1e-7
