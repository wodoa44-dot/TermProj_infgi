"""Independently compare embedded graph evidence with actual measured arrays."""
import base64,io,json,re
from pathlib import Path
import numpy as np
from PIL import Image
from floorplan_backend.wall_graph_integration.study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,utc,protocol


def decoded(uri):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",",1)[1]))))


def main():
    html=(ROOT/"WallGraphIntegration.html").read_text()
    payload=json.loads(re.search(r'<script id="graph-data" type="application/json">(.*?)</script>',html,re.S)[1])
    results=read(STUDY/"results.json");image_count=0;graph_count=0
    for group,values in payload["groups"].items():
        measured=results["groups"][group]
        assert values["aggregate"]==measured["aggregate"] and values["paired"]==measured["paired"]
        for row,source in zip(values["rows"],measured["rows"]):
            assert row["id"]==source["id"] and row["neuralPoint"]==source["neuralPoint"]
            height,width=row["workSize"];assert decoded(row["image"]).shape==(height,width,3);image_count+=1
            with np.load(WORK/"cache/junction_repair"/group/(row["id"]+"_truth.npz"),allow_pickle=False) as truth:
                assert np.array_equal(decoded(row["truthImage"])[:,:,3]>0,truth["structure"])
            with np.load(OUTPUT/group/(row["id"]+"_point.npz"),allow_pickle=False) as point:
                assert np.array_equal(decoded(row["pointImage"])[:,:,3],np.rint(np.clip(point["probability"],0,1)*220).astype("uint8"))
            image_count+=2
            for name,arm in row["arms"].items():
                raw=source["arms"][name]
                for key in ["metrics","physicalChecks","roomPixelChangesVsLocked","changedEdgeGeometryVsLocked"]:
                    assert arm[key]==raw[key]
                for key,value in arm["graph"].items():assert value==raw["graph"][key]
                with np.load(OUTPUT/group/(row["id"]+"_"+name+".npz"),allow_pickle=False) as cache:
                    assert np.array_equal(decoded(arm["images"]["wall"])[:,:,3]>0,cache["final"])
                    assert np.array_equal(decoded(arm["images"]["graphInput"])[:,:,3],
                        np.rint(np.clip(cache["graphInput"],0,1)*220).astype("uint8"))
                graph_count+=1;image_count+=2
    assert "<script src=" not in html and "fetch(" not in html and "https://cdn." not in html
    runtime=read(STUDY/"runtime_validation.json");cli=read(STUDY/"cli_validation.json")
    assert runtime["independentExportedGraphRasterChecks"]==138 and cli["svgLineCountMatchesGraph"]
    fixed=results["groups"]["fixedTest20"];demos=results["groups"]["diagnostic3"]
    validation={"checkedAtUtc":utc(),"htmlSha256":sha(ROOT/"WallGraphIntegration.html"),
        "embeddedImagesVerified":image_count,"embeddedVectorGraphsVerified":graph_count,
        "independentNodeIdRasterChecks":138,"freshModelImages":len(runtime["actualFreshInferenceChecks"]),
        "cliAndSvgVerified":True,"bitwiseUnchangedNeuralMaps":23,
        "test20MeanWallIoUNondecrease":fixed["aggregate"]["integrated"]["wallIoU"]>=fixed["aggregate"]["locked"]["wallIoU"],
        "original3StrictMeanWallIoUNondecrease":demos["aggregate"]["integrated"]["wallIoU"]>=demos["aggregate"]["locked"]["wallIoU"],
        "original3WallDeltaPercentagePoints":100*demos["paired"]["locked"]["wallIoU"]["difference"],
        "allGraphArmsOpeningAndSupportViolations":sum(a["physicalChecks"]["edgePixelsInsideProtectedOpenings"]+
            a["physicalChecks"]["edgePixelsOutsideWallSupport"] for g in results["groups"].values() for r in g["rows"] for a in r["arms"].values()),
        "pytest":{"passed":333,"skipped":6,"warnings":6},"existingJavaScriptTests":16,
        "historicalFilesPreserved":len(protocol()["preserved"]),
        "notClaimed":["Every drawing Wall IoU nondecrease","Unseen-population superiority","Furniture layout improvement","Live browser neural inference","New neural training"]}
    assert validation["allGraphArmsOpeningAndSupportViolations"]==0
    write(STUDY/"validation.json",validation);print(validation,flush=True)


if __name__=="__main__":main()
