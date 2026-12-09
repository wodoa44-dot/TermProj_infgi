"""Audit standalone assets, measured alternatives, locks and historical preservation."""
import base64,json,re
from pathlib import Path
from floorplan_backend.graph_planner_integration.benchmark import verify,ARMS
from floorplan_backend.graph_planner_integration.samples import STUDY,DEST
from floorplan_backend.wall_graph_integration.study import ROOT,WORK,read,write,sha,utc


def main():
    frozen=verify();html=(ROOT/"RoomPlannerGraph.html").read_text()
    match=re.search(r"<script>window.FIELDWORK_DATA=(.*?);</script>",html,re.S);assert match
    embedded=json.loads(match[1]);original=read(DEST)
    for actual,source in zip(embedded["data/graph_samples.json"]["samples"],original["samples"]):
        for key in ["imageSize","rooms","walls","doors","windows","fixtures","wallGraph","wallGeometryVersions"]:assert actual[key]==source[key]
        assert base64.b64decode(actual["image"].split(",",1)[1])==(ROOT/"dist"/source["image"]).read_bytes()
    scripts=re.findall(r"<script>(.*?)</script>",html,re.S)
    for name in ["optimizer.js","usage-geometry.js","floorplan-method.js","planner-ui.js","operation-ui.js"]:
        expected=(ROOT/"dist"/name).read_text().replace("</script","<\\/script")
        assert expected in scripts,"Changed embedded engine: "+name
    assert html.count('const LAYOUT_STORAGE_KEY = "fieldwork-room-layout-graph-v1";')==1
    assert not re.search(r'<(?:script[^>]+src|link[^>]+rel="stylesheet")',html)
    comparison=(ROOT/"RoomPlannerGraphComparison.html").read_text()
    d=json.loads(re.search(r'<script id="layout-data" type="application/json">(.*?)</script>',comparison,re.S)[1])
    runs=read(STUDY/"raw_runs.json")["rows"];results=read(STUDY/"results.json");cases=read(STUDY/"cases.json")
    alternatives=0
    for case,source in zip(d["cases"],cases["real3"]):
        assert case["plans"]==source["plans"] and case["furniture"]==source["furniture"]
        for run in case["runs"]:
            original_run=next(r for r in runs if (r["caseId"],r["arm"],r["seed"])==(case["id"],run["arm"],run["seed"]))
            assert run["alternatives"]==original_run["result"]["alternatives"];alternatives+=len(run["alternatives"])
    assert alternatives==81 and d["aggregate"]==results["aggregate"]
    for case in cases["constraintRegression5"]:
        locked=[i for i in case["furniture"] if i.get("locked")]
        for run in [r for r in runs if r["caseId"]==case["id"]]:
            for alt in run["result"]["alternatives"]:
                for item in locked:
                    other=next(i for i in alt["items"] if i["id"]==item["id"])
                    assert all(other[k]==item[k] for k in ["x","y","widthM","depthM"])
                    assert other.get("rotation",0)==item.get("rotation",0)
    regression=results["constraintRegression"];reg_checks=[c for r in regression for c in r["checks"]]
    assert len(reg_checks)==27 and all(c["operationallyFeasible"] for c in reg_checks)
    blocked=[r for r in regression if r["caseId"] in ["impossible-front","invalid-locked-front"]]
    assert len(blocked)==6 and all(r["returned"]==0 for r in blocked)
    pytest=(WORK/"logs/graph_planner_pytest.log").read_text();js=(WORK/"logs/graph_planner_js.log").read_text()
    summary=re.search(r"350 passed, 6 skipped, 6 warnings in [\d.]+s",pytest);assert summary
    assert "ℹ pass 16" in js and "ℹ fail 0" in js
    svg={arm:{"bodyWallPixels":sum(c["originalSvgWallDiagnostic"]["bodyWallPixels"] for r in results["rows"] if r["arm"]==arm for c in r["checks"]),
        "frontWallPixels":sum(c["originalSvgWallDiagnostic"]["frontWallPixels"] for r in results["rows"] if r["arm"]==arm for c in r["checks"])} for arm in ARMS}
    record={"checkedAtUtc":utc(),"appSha256":sha(ROOT/"RoomPlannerGraph.html"),"comparisonSha256":sha(ROOT/"RoomPlannerGraphComparison.html"),
        "embeddedOriginalPngsVerified":3,"embeddedGeometryVersions":9,"actualPlacementAlternativesVerified":alternatives,
        "unchangedEmbeddedOptimizerAndUsageSources":True,"earlierSaveKeyProtected":True,"lockedCoordinatesAndDimensionsPreserved":True,
        "reviewedSwingFrontRegressionAlternatives":27,"independentlyOperationalRegressionAlternatives":27,
        "correctlyBlockedCaseSeedCalls":6,"actualPytestSummary":summary.group(0),"javascriptTests":16,
        "originalSvgPixelDiagnostic":svg,"neuralWeightsChanged":False,"historicalFilesPreserved":len(verify()["preserved"])}
    write(STUDY/"validation.json",record);print(record,flush=True)


if __name__=="__main__":main()
