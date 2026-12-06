"""Freeze labeled measured fixtures and known-model operation-space tasks."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.operation_oracle import prepare_reference


def rect(x,y,w,h,identifier):return {"id":identifier,"polygon":[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]}
def door(x=20,y=100,right=False,identifier="entry"):
    value=rect(x-10 if right else x,y,10,100,identifier)
    value["swing"]={"reviewed":True,"hinge":[x,y],"closedTip":[x,y+100],"sweepDeg":90 if right else -90,"marginM":.05,"thicknessM":.04,"source":"Synthetic known fixture; not a CNN hinge prediction"}
    return value
def plan(w=660,h=500):return {"imageSize":{"width":w+40,"height":h+40},"rooms":[{**rect(20,20,w,h,"room"),"name":"Living room"}],"walls":[],"doors":[door()],"fixtures":[],"windows":[],"entryDoorId":"entry"}
def request(identifier,kind,w,d,room="room",preference="against wall",front="bottom",depth=.7,locked=False,x=350,y=300,rotation=0):
    return {"id":identifier,"label":identifier+" "+kind,"type":kind,"widthM":w,"depthM":d,"roomId":room,"preference":preference,"allowRotation":True,"locked":locked,"x":x,"y":y,"rotation":rotation,"usage":{"enabled":True,"frontSide":front,"widthM":max(.7,d if front in ("left","right") else w),"depthM":depth}}


def main():
    directory=ROOT/"docs/operation_space_improvement";destination=directory/"cases.json"
    if destination.exists():raise FileExistsError("Cases are frozen; use a new explicit experiment rather than overwriting")
    cases=[]
    def add(identifier,p,items,purpose,expected_blocked=False):
        cases.append({"id":identifier,"kind":"synthetic_measured_geometry","purpose":purpose,"plan":p,"furniture":items,"calibration":{"pixelsPerMeter":100,"status":"Known synthetic dimensions; user-selected use depths, not ergonomic standards"},"expectedBlocked":expected_blocked})
    living=[request("sofa","sofa",2,.9),request("desk","desk",1.2,.6,preference="near window"),request("wardrobe","wardrobe",1.2,.6),request("chair","chair",.5,.5)]
    p=plan();p["windows"]=[rect(300,15,130,10,"window")];add("hinged-living",p,copy.deepcopy(living),"Swept entry, window anchor and clear furniture fronts")
    p=plan();p["doors"]=[door(680,100,True)];add("mirrored-entry",p,copy.deepcopy(living),"Reversed hinge and sweep; no mirrored-direction assumption")
    p=plan();p["doors"].append(door(680,320,True,"exit"));add("opposing-doors",p,copy.deepcopy(living),"Preserve inter-door circulation with two independent swings")
    p=plan(780,520);p["fixtures"]=[rect(350,230,80,70,"fixed-island")];add("fixed-island",p,copy.deepcopy(living),"Architectural circulation around a fixed island")
    p=plan(740,500);p["rooms"][0]["holes"]=[[[310,180],[390,180],[390,280],[310,280]]];add("room-hole",p,copy.deepcopy(living),"Keep complete fronts and walking squares outside an interior hole")
    p=plan(650,380);p["windows"]=[rect(280,15,130,10,"window")];add("window-study",p,[request("desk","desk",1.4,.65,preference="near window"),request("bookcase","bookshelf",1.2,.4),request("chair","chair",.5,.5)],"Window-projected architectural anchors with usable desk frontage")
    p=plan(220,700);p["doors"]=[];p.pop("entryDoorId");add("narrow-room",p,[request("desk","desk",1.2,.6),request("wardrobe","wardrobe",1.4,.6),request("chair","chair",.5,.5)],"Narrow assigned room; shared front zones are allowed but footprints cannot block them")
    angle=math.radians(23);transform=lambda x,y:[150+x*math.cos(angle)-y*math.sin(angle),70+x*math.sin(angle)+y*math.cos(angle)]
    p={"imageSize":{"width":800,"height":650},"rooms":[{"id":"room","name":"Bedroom","polygon":[transform(x,y) for x,y in ((0,0),(620,0),(620,260),(0,260))]}],"walls":[],"doors":[],"fixtures":[],"windows":[{"id":"window","polygon":[transform(x,y) for x,y in ((260,-5),(360,-5),(360,5),(260,5))]}]}
    add("angled-bedroom",p,[request("bed","bed",1.9,1.2,front="right"),request("desk","desk",1.1,.5,preference="near window"),request("wardrobe","wardrobe",1.1,.5)],"Non-axis-aligned room boundary; wall-relative orientation matters")
    p=plan(820,500);p["rooms"]=[{**rect(20,20,330,500,"bedroom"),"name":"Bedroom"},{**rect(390,20,450,500,"living"),"name":"Living room"}];p["walls"]=[rect(350,20,40,210,"wall-top"),rect(350,340,40,180,"wall-bottom")];p["doors"].append({**rect(340,230,60,110,"internal"),"swing":{"reviewed":True,"hinge":[390,230],"closedTip":[390,340],"sweepDeg":-90,"marginM":.05,"thicknessM":.04}})
    add("semantic-two-rooms",p,[request("bed","bed",1.5,2,room=""),request("sofa","sofa",2,.9,room=""),request("desk","desk",1.2,.6,room=""),request("wardrobe","wardrobe",1.2,.6,room="bedroom")],"Room labels guide unassigned requests; reviewed entry and internal Door connect the room graph")
    p=plan();items=copy.deepcopy(living);items[2].update(locked=True,x=600,y=180,rotation=90);add("reviewed-lock",p,items,"Keep a reviewed fixed pose while arranging other front-use zones")
    p=plan(300,240);p["doors"]=[];p.pop("entryDoorId");add("impossible-front",p,[request("large-desk","desk",1.2,.6,depth=3)],"A clear footprint is insufficient when the requested front cannot fit",True)
    p=plan();items=[request("locked-desk","desk",1.2,.6,locked=True,x=350,y=480)];add("invalid-locked-front",p,items,"Refuse to move or silently drop a locked item whose front crosses the room boundary",True)
    known=json.loads((ROOT/"docs/arrangement_improvement/cases.json").read_text())
    for old in known["cases"][:3]:
        items=copy.deepcopy(old["furniture"][:4])
        for item in items:item["usage"]={"enabled":True,"frontSide":"bottom","widthM":max(.7,item["widthM"]),"depthM":.65}
        cases.append({"id":"known-"+old["id"],"kind":"known_model_geometry_assumed_scale","purpose":"Front-use operation on unchanged known CNN polygons; hinges remain unreviewed","plan":copy.deepcopy(old["plan"]),"furniture":items,"calibration":old["calibration"],"expectedBlocked":False})
    for case in cases:case["reference"]=prepare_reference(case)
    record={"schemaVersion":1,"scope":"Twelve synthetic operation fixtures and three known model-plan tasks; not a fresh model holdout","sourcePlanManifestSha256":hashlib.sha256((ROOT/"dist/data/floorplans.json").read_bytes()).hexdigest(),"cases":cases}
    destination.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8",newline="\n");print(f"Frozen {len(cases)} operation-space cases with common open-leaf references")


if __name__=="__main__":main()
