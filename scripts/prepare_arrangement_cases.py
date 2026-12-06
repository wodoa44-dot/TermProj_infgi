"""Freeze paired layout tasks before observing either optimizer's output.

Only static GEOS reference geometry is computed here. No model inference or
optimizer execution occurs. Actual-plan physical widths are test assumptions.
"""
from __future__ import annotations

from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from arrangement_oracle import Oracle

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/"docs/arrangement_improvement"
PPM=100


def sha(path,canonical_lf=False):
    data=path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n",b"\n") if canonical_lf else data).hexdigest()


def polygon(points):return {"polygon":[[round(20+x*PPM,6),round(20+y*PPM,6)] for x,y in points]}


def rectangle(x,y,w,h):return polygon([(x,y),(x+w,y),(x+w,y+h),(x,y+h)])


def plan(name,w,h,doors,fixtures=(),walls=(),outline=None,holes=(),rooms=None):
    room={**(polygon(outline) if outline else rectangle(0,0,w,h)),"id":"room","name":"Living room",
          "holes":[rectangle(*hole)["polygon"] for hole in holes]}
    return {"id":name,"imageSize":{"width":round((w+.4)*PPM),"height":round((h+.4)*PPM)},
        "rooms":rooms or [room],"doors":[{**rectangle(*d),"id":f"door-{i+1}"} for i,d in enumerate(doors)],
        "fixtures":[{**rectangle(*f),"id":f"fixture-{i+1}"} for i,f in enumerate(fixtures)],
        "walls":[{**rectangle(*f),"id":f"wall-{i+1}"} for i,f in enumerate(walls)],"windows":[]}


def items(count=6,compact=False):
    specs=[("sofa",1.6,.8),("desk",1.1,.6),("wardrobe",1.0,.55),("table",1.0,.65),
           ("chair",.5,.5),("chair",.5,.5),("desk",.9,.5),("bookshelf",.9,.4)]
    if compact:specs=[(t,w*.8,d*.8) for t,w,d in specs]
    return [{"id":f"item-{i+1}","label":t.title()+f" {i+1}","type":t,"widthM":round(w,6),"depthM":round(d,6),
        "roomId":"room","rotation":0,"allowRotation":True,"preference":"against wall" if i%3==0 else "","locked":False}
        for i,(t,w,d) in enumerate(specs[:count])]


def case(identifier,partition,geometry,count=6,compact=False,locked=False):
    furniture=items(count,compact)
    if locked:furniture[0].update(x=320,y=270,rotation=17,locked=True,widthM=1.6,depthM=.8)
    return {"id":identifier,"partition":partition,"kind":"synthetic_known_geometry","plan":geometry,"furniture":furniture,
        "calibration":{"pixelsPerMeter":PPM,"status":"Synthetic exact dimensions in metres; 20px image margin"}}


def two_rooms(name,left=3.2,corridor=1.6,right=3.2,height=4.):
    rooms=[{**rectangle(0,0,left,height),"id":"left","name":"Living room"},
           {**rectangle(left,1.4,corridor,1.2),"id":"hall","name":"Hallway"},
           {**rectangle(left+corridor,0,right,height),"id":"right","name":"Bedroom"}]
    geometry=plan(name,left+corridor+right,height,[(-.08,1.55,.22,.9),(left-.12,1.55,.25,.9),
        (left+corridor-.12,1.55,.25,.9),(left+corridor+right-.14,1.55,.22,.9)],rooms=rooms)
    return geometry


def build_cases(samples):
    cases=[]
    for index,sample in enumerate(samples):
        room=max(sample["rooms"],key=lambda r:r.get("netAreaPixels",r.get("areaPixels",0)))
        furniture=items([4,6,5][index],compact=True)
        for item in furniture:item["roomId"]=room["id"]
        geometry={key:sample.get(key,[]) for key in ("rooms","walls","doors","fixtures","windows")}
        geometry.update(id=sample["id"],imageSize=sample["imageSize"],image=sample.get("image"),provenance=sample.get("provenance"))
        cases.append({"id":f"actual-{index+1:02d}","partition":"development" if index<2 else "holdout", "kind":"actual_cleaned_model_geometry",
            "plan":geometry,"furniture":furniture,"calibration":{"pixelsPerMeter":sample["imageSize"]["width"]/10,
                "status":"ASSUMED image width10m solely for paired testing; not a real measurement"}})
    cases.extend([
        case("dev-wide-crossing","development",plan("dev-wide",7,5,[(-.08,1.8,.22,1),(6.86,1.8,.22,1)],[(3.1,2.0,.6,.7)])),
        case("dev-same-wall-doors","development",plan("dev-same",6,4.5,[(.6,-.08,.9,.22),(4.4,-.08,.9,.22)],[(2.7,2.7,.6,.7)])),
        case("dev-concave","development",plan("dev-L",6,5,[(-.08,.6,.22,.9),(1.0,4.86,.9,.22)],outline=[(0,0),(6,0),(6,2),(3,2),(3,5),(0,5)]),5,True),
        case("dev-hole","development",plan("dev-hole",6.5,5.5,[(-.08,2.2,.22,.9),(6.36,2.2,.22,.9),(2.9,-.08,.9,.22)],holes=[(2.6,2.0,1,1.2)])),
        case("dev-two-rooms","development",two_rooms("dev-two")),
        case("dev-locked","development",plan("dev-locked",6,5,[(-.08,1.8,.22,.9),(5.86,1.8,.22,.9),(4.3,-.08,.9,.22)],[(.3,3.5,.5,.7)]),5,locked=True),
        case("test-offset-doors","holdout",plan("test-offset",6.4,4.6,[(-.08,3.0,.22,.9),(6.26,.6,.22,.9),(2.8,-.08,.9,.22)],[(1.9,1.8,.5,.8)]),6),
        case("test-gallery","holdout",plan("test-gallery",8.5,2.5,[(-.08,.8,.22,.9),(8.36,.8,.22,.9),(3.8,-.08,.9,.22)],[(5.2,.1,.5,.4)]),6,True),
        case("test-U","holdout",plan("test-U",7,5,[(-.08,3.4,.22,.9),(6.86,3.4,.22,.9),(3,-.08,.9,.22)],outline=[(0,0),(7,0),(7,5),(4.8,5),(4.8,1.8),(2.2,1.8),(2.2,5),(0,5)]),6,True),
        case("test-two-holes","holdout",plan("test-holes",7,5.5,[(-.08,2.2,.22,.9),(6.86,2.2,.22,.9),(3,5.36,.9,.22)],holes=[(2,1.5,.7,2),(4.2,1,.6,1.5)])),
        case("test-disconnected","holdout",plan("test-disconnected",8.4,4,[(-.08,1.5,.22,.9),(8.26,1.5,.22,.9)],rooms=[{**rectangle(0,0,4,4),"id":"left","name":"Living room"},{**rectangle(4.4,0,4,4),"id":"right","name":"Bedroom"}])),
        case("test-oversized","holdout",plan("test-oversized",4.8,3.8,[(-.08,1.4,.22,.9),(4.66,1.4,.22,.9)]),4,True),
        case("test-dense-eight","holdout",plan("test-dense",5.8,4.8,[(.5,-.08,.9,.22),(4.2,-.08,.9,.22),(2.4,4.66,.9,.22)],[(1.4,2.0,.8,.7)]),8,True),
        case("test-foyer","holdout",two_rooms("test-foyer",3.4,1.0,3.4,4.4),6,True),
        case("test-island","holdout",plan("test-island",7.2,5.8,[(-.08,.7,.22,.9),(-.08,4,.22,.9),(7.06,.7,.22,.9),(7.06,4,.22,.9)],[(2.6,2.3,2,1.2)],[(1.4,.3,.12,1.0)]),7),
    ])
    for entry in cases:
        if entry["id"] in ("dev-two-rooms","test-foyer","test-disconnected"):
            for index,item in enumerate(entry["furniture"]):item["roomId"]="left" if index<len(entry["furniture"])/2 else "right"
        if entry["id"]=="test-oversized":entry["furniture"][0].update(widthM=6.,depthM=4.,label="Known oversized request")
    assert sum(c["partition"]=="development" for c in cases)==8
    assert sum(c["partition"]=="holdout" for c in cases)==10
    return cases


def main():
    source=ROOT/"dist/data/floorplans.json";baseline=json.loads((DIRECTORY/"baseline.json").read_text())
    if sha(source)!=baseline["planManifestSha256"]:raise ValueError("Published baseline plan manifest changed")
    if (DIRECTORY/"cases.json").exists():raise FileExistsError("Cases already frozen; use recorded cases instead of overwriting")
    cases=build_cases(json.loads(source.read_text())["samples"])
    for entry in cases:
        oracle=Oracle(entry);entry["reference"]=oracle.prepare_reference()
        fixed=[i for i in entry["furniture"] if i.get("locked")]
        if fixed and oracle.physical_errors(fixed):raise ValueError(f"Invalid prescribed locked furniture in {entry['id']}")
        print(f"Frozen static references: {entry['id']} ({entry['partition']}), {len(entry['reference']['doorPairs'])} eligible door pairs",flush=True)
    frozen=datetime.now(timezone.utc).isoformat()
    payload={"schemaVersion":1,"frozenAtUtc":frozen,"sourcePlanManifestSha256":sha(source),"cases":cases}
    cases_path=DIRECTORY/"cases.json";cases_path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    protocol={"schemaVersion":1,"frozenAtUtc":frozen,"baseline":baseline,"casesSha256":sha(cases_path),
        "seeds":[2039,2040,2041],"restarts":24,"maxCandidateTrials":20,"timeoutMs":15000,
        "partitions":{"development":8,"holdout":10},"furnitureCountRange":[4,8],"oracleGridStepM":.1,"walkwayM":.5,
        "doorReferencePolicy":"Frozen cell sets per door/adjacent room/original component; full walking square strictly inside that room. Sides are resolved by adjacent room, not every physical normal side. Original unavailable/disconnected pairs excluded and disclosed.",
        "servicePolicy":"ANY-SIDE perimeter access; full walking square strictly inside assigned room. Centre-to-footprint distance <= sqrt(2)*walkway/2+0.10m. Fixed room-access sets are fallback usability proxies only when the original component has no available Door port.",
        "completionPolicy":"Primary common physical completion counts geometry-valid items with certified service access from a fixed door/room reference only if all original Door tasks and displayed corridors remain valid. Every input request remains the denominator. Raw nominal counts and their regressions are always reported separately. Full feasible alternatives additionally require every placed item served.",
        "representativePolicy":"Among geometry-valid outputs: maximum independently feasible placed, then nominal placed, then fixed-task reachability, then minimum mean door detour. First-returned metrics are also retained; best-of-returned is not a claim about default UI choice.",
        "diversityPolicy":"Match identical furniture types/dimensions/constraints by minimum assignment; exclude locked poses; square rotations and ID swaps do not add a scene. Threshold0.30m mean translation/rectangle90degree penalty.",
        "promotion":{"allReturnedGeometryAndDisplayedRoutesValid":True,"noCaseSeedFeasiblePlacedRegression":True,
            "aggregateCompletionNonLower":True,"aggregateDistinctFeasibleAlternativeCoverageNonLower":True,
            "aggregateDoorAndServiceTaskReachabilityNonLower":True,"meanMinimumDoorApproachCoverageNonLower":True,
            "matchedDoorPairMeanDetourRelativeImprovementAtLeast":.02,"perOptimizerCallRuntimeLimitMs":15000},
        "workDefinitions":{"candidateProbes":"Every static room/x/y/rotation test","viableCandidates":"Candidates passing static geometry",
            "candidateTrials":"Actual dynamic placement attempts within the20candidate cap","validateCalls":"Internal full validator entries",
            "navigationCalls":"Internal navigation entries including cache hits","navigationCacheHits":"Returned internal cached navigations",
            "bfsExpansions":"Queue/heap nodes popped across component and shortest-path traversals","gridBuilds":"Internal navigation grid construction calls"},
        "timingPolicy":"Unmodified optimize call in an isolated worker, after module load. Old/new order alternates. Independent oracle and instrumentation excluded from reported search latency.",
        "instrumentationPolicy":"Exact baseline file remains unchanged; counter-only VM derivation recorded separately and poses checked against unmodified output once per development case. Candidate exposes result.work; equal restarts do not imply equal work.",
        "limitations":["Synthetic fixtures are clearly labeled; actual model plans are already known and use assumed10m image widths, not surveyed measurements.","Held-out means newly fixed request/geometry tasks not used for development output tuning, not unseen real-world floorplans.","The independent0.10m graph can miss continuous routes; certified returned corridors use exact GEOS geometry.","No learned furniture-layout accuracy, ergonomic ground truth or accessibility certification is claimed."],
        "sourceHashFormat":"Source files canonical LF; artifact bindings exact bytes",
        "sourceSha256":{p.relative_to(ROOT).as_posix():sha(p,True) for p in [Path(__file__),Path(__file__).with_name("arrangement_oracle.py"),ROOT/"dist/vendor/polygon-clipping.umd.min.js"]}}
    (DIRECTORY/"protocol.json").write_text(json.dumps(protocol,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print("Frozen8development+10held-out tasks; no optimizer outputs were generated",flush=True)


if __name__=="__main__":main()
