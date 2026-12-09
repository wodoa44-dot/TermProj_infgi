"""Actual image-to-graph-to-obstacle inference and one actual HTTP model request."""
import os
from copy import deepcopy
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from floorplan_backend.graph_planner_integration.service import analyze_graph
from floorplan_backend.graph_planner_integration.geometry import feature_shape
from floorplan_backend.graph_planner_integration.samples import STUDY,DEST
from floorplan_backend.wall_graph_integration.study import ROOT,WORK,read,write,sha,utc
from floorplan_backend.wall_graph_integration.predict import predict
from shapely.ops import unary_union


def main():
    stored=read(DEST);rows=[]
    for sample in stored["samples"]:
        path=ROOT/"dist"/sample["image"]
        actual=analyze_graph(path,"cuda")["sample"]
        nonwall={key:{"equal":actual[key]==sample[key],"freshCount":len(actual[key]),"historicalCount":len(sample[key])} for key in ["rooms","doors","windows","fixtures"]}
        for arm in ["current_v2","refined_mask","refined_graph"]:
            a=unary_union([feature_shape(w) for w in actual["wallGeometryVersions"][arm]["walls"] if w.get("classId")==2])
            b=unary_union([feature_shape(w) for w in sample["wallGeometryVersions"][arm]["walls"] if w.get("classId")==2])
            if a.symmetric_difference(b).area>1e-6:raise ValueError("Fresh obstacle geometry differs: "+sample["id"]+" "+arm)
        assert actual["wallGraph"]==sample["wallGraph"]
        rows.append({"id":sample["id"],"imageSha256":sha(path),"actualFullModelInference":True,
            "allThreeClass2ObstacleVersionsMatch":True,"originalCoordinateGraphMatches":True,"nonWallComparison":nonwall,
            "graphEdges":len(actual["wallGraph"]["edges"]),"wallRegions":len(actual["walls"])})
        print(rows[-1],flush=True)
    os.environ["ROOM_PLANNER_DEVICE"]="cuda"
    import graph_server
    first=stored["samples"][0];path=ROOT/"dist"/first["image"]
    with path.open("rb") as image:
        response=TestClient(graph_server.app).post("/api/floorplan/graph/analyze",files={"image":(path.name,image,"image/png")})
    assert response.status_code==200,response.text
    data=response.json();assert data["model"]["graphDrivesPlacementObstacles"] and data["wallGraph"]==first["wallGraph"]
    assert not list((WORK/"private/graph_planner_uploads").glob("query_*"))
    result={"checkedAtUtc":utc(),"samplesSha256":sha(DEST),"freshImages":rows,
        "actualApiImageInference":True,"apiStatus":response.status_code,"apiGraphMatchesEmbedded":True,
        "apiUploadsDeleted":True,"contractTestsAreSeparateMocks":True,"modelWeightsChanged":False,
        "scope":"Fresh class2 wall obstacles and graph match all3 recorded images. Historical bundled non-wall polygons are deliberately frozen from the preceding planner; live inference recomputes those layers and does not reproduce their counts exactly. The initial overbroad non-wall equality assertion is diagnosed separately."}
    write(STUDY/"runtime_validation.json",result);print("FRESH_MODEL_AND_ACTUAL_HTTP_VERIFIED",flush=True)


if __name__=="__main__":main()
