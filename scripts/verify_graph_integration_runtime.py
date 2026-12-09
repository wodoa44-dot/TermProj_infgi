"""Check fresh encoder inference and independently validate exported graph rasters."""
import cv2,numpy as np
from floorplan_backend.wall_graph_integration.predict import predict
from floorplan_backend.wall_graph_integration.decoder import line_mask,geometry_set
from floorplan_backend.wall_graph_integration.study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,utc,protocol

checks=[];point_name=read(ROOT/"docs/wall_point_refinement/selection.json")["selected"]["name"]
for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
    image=ROOT/"dist"/sample["image"]
    cache,output,result,graph_input,reference=predict(image,"cuda")
    probability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy()
    with np.load(OUTPUT/"diagnostic3"/(sample["id"]+"_integrated.npz"),allow_pickle=False) as evaluated:
        room_diff=int(np.count_nonzero(result["room_mask"]!=evaluated["rooms"]))
        graph_diff=int(np.count_nonzero(line_mask(result["graph"])!=evaluated["graph"]))
    with np.load(WORK/"cache/wall_point_refinement/diagnostic3"/(sample["id"]+"_"+point_name+".npz"),allow_pickle=False) as before:
        point_error=float(abs(probability-before["probability"]).max())
    evaluated_graph=read(OUTPUT/"diagnostic3"/(sample["id"]+"_integrated_graph.json"))
    if room_diff or graph_diff or point_error or geometry_set(result["graph"])!=geometry_set(evaluated_graph):
        raise ValueError("Fresh inference or graph differs from measured arrays")
    checks.append({"id":sample["id"],"imageSha256":sha(image),"roomPixelDifferences":room_diff,
        "graphRasterDifferences":graph_diff,"pointProbabilityMaxDifference":point_error,
        "freshGraphNodes":len(result["graph"]["nodes"]),"freshGraphEdges":len(result["graph"]["edges"]),
        "newGraphInputUsed":result["graph"]["integration"]["newHeatmapActuallyPassedToDecoder"]})
    print(checks[-1],flush=True)
# Independent Bresenham raster check uses exported node/edge IDs, not decoder.line_mask.
result=read(STUDY/"results.json");graph_checks=0
for group,values in result["groups"].items():
    for row in values["rows"]:
        for name,arm in row["arms"].items():
            graph=arm["graph"];height,width=row["workSize"]
            rebuilt=np.zeros((height,width),np.uint8)
            for edge in graph["edges"]:
                first=graph["nodes"][edge["first"]]["point"];last=graph["nodes"][edge["last"]]["point"]
                if not np.array_equal(np.asarray([first,last]),np.asarray(edge["points"])):raise ValueError("Broken edge/node association")
                cv2.line(rebuilt,tuple(np.rint(first).astype(int)),tuple(np.rint(last).astype(int)),1,1)
            with np.load(OUTPUT/group/(row["id"]+"_"+name+".npz"),allow_pickle=False) as arrays:
                if not np.array_equal(rebuilt.astype(bool),arrays["graph"]):raise ValueError("Graph JSON/raster mismatch")
            graph_checks+=1
write(STUDY/"runtime_validation.json",{"checkedAtUtc":utc(),"selectionSha256":sha(STUDY/"selection.json"),
    "resultsSha256":sha(STUDY/"results.json"),"actualFreshInferenceChecks":checks,
    "independentExportedGraphRasterChecks":graph_checks,"preservedFiles":len(protocol()["preserved"])})
print({"finished":"runtime validation","freshImages":len(checks),"graphExports":graph_checks},flush=True)
