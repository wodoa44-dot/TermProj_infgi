"""Audit embedded evidence against actual measured masks; no browser mocks."""
import base64
import io
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from floorplan_backend.junction_repair.study import ROOT,STUDY,OUTPUT,read,write,sha,utc,protocol

text=(ROOT/"JunctionRepair.html").read_text()
match=re.search(r'<script type="application/json" id="repair-data">(.*?)</script>',text,re.S)
data=json.loads(match[1])
actual=read(STUDY/"results.json")
if data["resultSha256"]!=sha(STUDY/"results.json"):raise ValueError("Stale report")
if re.search(r'<(?:script|img|link)[^>]+(?:src|href)=["\']https?://',text):
    raise ValueError("Runtime network dependency")
count=0
for group,values in data["groups"].items():
    source={row["id"]:row for row in actual["groups"][group]["rows"]}
    for row in values["rows"]:
        origin=source[row["id"]]
        if row["imageSha256"]!=origin["imageSha256"]:raise ValueError("Input mismatch")
        for name,arm in row["arms"].items():
            for stage in ["raw","final"]:
                for key,value in arm[stage].items():
                    if value!=origin["arms"][name][stage].get(key):raise ValueError("Incorrect displayed metric")
            if name not in data["visualModels"]:continue
            with np.load(OUTPUT/group/(row["id"]+"_"+name+".npz"),allow_pickle=False) as cached:
                for key,uri in arm["images"].items():
                    decoded=np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",",1)[1]))).convert("RGBA"))
                    expected=cached[key]
                    if key in ["raw","final"]:
                        if not np.array_equal(decoded[:,:,3]>0,expected):raise ValueError("Wrong structural overlay")
                    elif decoded.shape[:2]!=expected.shape or abs(decoded[:,:,3]/220-expected).max()>0.5/220+1e-7:
                        raise ValueError("Wrong confidence overlay")
                    count+=1
        official=origin["arms"]["hawp_official"]["proposalPoint"]
        for name in ["old_integrated","repaired_integrated"]:
            if row["arms"][name]["proposalPoint"]!=official:raise ValueError("Alpha zero proposal mismatch")
write(STUDY/"asset_validation.json",{"checkedAtUtc":utc(),"htmlSha256":sha(ROOT/"JunctionRepair.html"),
    "resultsSha256":data["resultSha256"],"decodedMeasuredOverlays":count,"cases":23,"visualModels":10,
    "confidenceQuantizationBound":0.5/220,"structuralPixelsExact":True,
    "allDisplayedMetricsMatchEvaluation":True,"integratedProposalsEqualOfficial":True,
    "runtimeExternalAssets":0,"preservedFiles":len(protocol()["preserved"])})
print({"passed":"embedded evidence audit","decodedOverlays":count,"cases":23,"visualModels":10})
