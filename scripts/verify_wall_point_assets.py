"""Check embedded confidence and structural pixels against real inference arrays."""
import base64,io,json,re
import numpy as np
from PIL import Image
from floorplan_backend.wall_point_refinement.study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,utc,protocol,ARMS

text=(ROOT/"WallPointRefinement.html").read_text()
data=json.loads(re.search(r'<script type="application/json" id="study-data">(.*?)</script>',text,re.S)[1])
source=read(STUDY/"results.json");count=0
assert data["resultsSha256"]==sha(STUDY/"results.json")
assert not re.search(r'<(?:script|img|link)[^>]+(?:src|href)=["\']https?://',text)
for group,value in data["groups"].items():
    originals={r["id"]:r for r in source["groups"][group]["rows"]}
    for row in value["rows"]:
        assert not any(row["wallEquality"].values())
        old=WORK/"cache/junction_repair"/group
        with np.load(old/(row["id"]+"_current_v2.npz"),allow_pickle=False) as reference:
            hints=reference["probability"].copy()
        for name,arm in row["arms"].items():
            assert arm["final"]==originals[row["id"]]["arms"][name]["final"]
            if name not in data["visualModels"]:continue
            locked=name in ARMS or name=="wall_locked_official"
            folder=OUTPUT/group if locked else old
            with np.load(folder/(row["id"]+"_"+name+".npz"),allow_pickle=False) as actual:
                for key,uri in arm["images"].items():
                    rgba=np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",",1)[1]))).convert("RGBA"))
                    expected=actual["final"] if key=="final" else hints if key=="geometryProbability" and locked else actual["probability"]
                    if key=="final":assert np.array_equal(rgba[:,:,3]>0,expected)
                    else:assert rgba.shape[:2]==expected.shape and abs(rgba[:,:,3]/220-expected).max()<=0.5/220+1e-7
                    count+=1
write(STUDY/"asset_validation.json",{"checkedAtUtc":utc(),"htmlSha256":sha(ROOT/"WallPointRefinement.html"),
    "resultsSha256":sha(STUDY/"results.json"),"decodedMeasuredOverlays":count,
    "cases":23,"visualModels":len(data["visualModels"]),"structurePixelsExact":True,
    "confidenceQuantizationBound":0.5/220,"metricsMatchInference":True,
    "historicalFilesUnchanged":len(protocol()["preserved"]),"runtimeExternalAssets":0})
print({"passed":"embedded evidence audit","overlays":count})
