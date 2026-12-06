"""Independent GEOS and analytic circular-sector operation-space checks.

No JavaScript collision predicate or app validation flag is used. The common
walking graph contains the reviewed open leaf, never the full temporary sweep.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, Point, MultiPoint, LineString, box
from scripts.arrangement_oracle import Oracle, feature_shape, item_shape

EPS=1e-7


def front_shape(item,ppm):
    use=item.get("usage")
    if not use or not use.get("enabled"):return None
    w,d=item["widthM"]/2,item["depthM"]/2;half=use["widthM"]/2;depth=use["depthM"]
    bounds={"bottom":(-half,d,half,d+depth),"top":(-half,-d-depth,half,-d),"left":(-w-depth,-half,-w,half),"right":(w,-half,w+depth,half)}[use["frontSide"]]
    x0,y0,x1,y1=bounds;angle=math.radians(item.get("rotation",0));ca,sa=math.cos(angle),math.sin(angle)
    return Polygon([(item["x"]+ppm*(x*ca-y*sa),item["y"]+ppm*(x*sa+y*ca)) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))])


def swing_parameters(door):
    swing=door.get("swing")
    if not swing or not swing.get("reviewed"):return None
    hinge=np.asarray(swing["hinge"],dtype=float);tip=np.asarray(swing["closedTip"],dtype=float)
    radius=float(np.linalg.norm(tip-hinge));start=math.atan2(*(tip-hinge)[::-1]);sweep=math.radians(swing["sweepDeg"])
    return hinge,radius,start,sweep,swing


def sector_intersects(geometry,door):
    """Intersect a linear wedge, then use exact distance to a circle center.

    At <=180deg the sector is convex. Positive clipped area with distance<R
    establishes positive sector intersection without approximating a round arc.
    """
    if geometry.is_empty:return False
    hinge,radius,start,sweep,_=swing_parameters(door);center=Point(*hinge)
    if geometry.distance(center)>=radius-EPS:return False
    extent=20*(radius+max(abs(v-hinge[k%2]) for k,v in enumerate(geometry.bounds))+1)
    angles=[start,start+sweep/2,start+sweep]
    wedge=MultiPoint([tuple(hinge),*[(hinge[0]+extent*math.cos(angle),hinge[1]+extent*math.sin(angle)) for angle in angles]]).convex_hull
    clipped=geometry.intersection(wedge)
    return clipped.area>EPS and clipped.distance(center)<radius-EPS


def expanded_for_margin(shape,margin):
    return MultiPoint([(x+dx,y+dy) for x,y in list(shape.exterior.coords)[:-1] for dx,dy in ((-margin,-margin),(-margin,margin),(margin,-margin),(margin,margin))]).convex_hull


def leaf_shape(door,ppm):
    hinge,radius,start,sweep,swing=swing_parameters(door);end=hinge+radius*np.array([math.cos(start+sweep),math.sin(start+sweep)]);normal=np.array([-math.sin(start+sweep),math.cos(start+sweep)])*swing["thicknessM"]*ppm/2
    return Polygon([hinge+normal,end+normal,end-normal,hinge-normal])


def open_case(case):
    value=copy.deepcopy(case);plan=value["plan"];plan.setdefault("fixtures",[])
    for door in case["plan"].get("doors",[]):
        if swing_parameters(door):plan["fixtures"].append({"id":"open-leaf:"+door["id"],"polygon":[list(p) for p in list(leaf_shape(door,case["calibration"]["pixelsPerMeter"]).exterior.coords)[:-1]]})
    return value


def prepare_reference(case):
    engine=Oracle(open_case(case));reference=engine.prepare_reference()
    # Unassigned requests may choose a semantic room. Keep all original fixed
    # references eligible; goals must still lie fully in the chosen output room.
    for request in reference["serviceRequests"]:
        original=next(i for i in case["furniture"] if i["id"]==request["itemId"])
        if not original.get("roomId"):
            for component,cells in enumerate(engine.components):
                if len(cells)<3 or any(r["component"]==component for r in reference["references"]):continue
                reference["references"].append({"id":f"unassigned-room-access:{component}","kind":"room-access-fallback","doorId":None,"component":component,"adjacentRoomIds":[],"cells":cells})
            request["referenceIds"]=[r["id"] for r in reference["references"]]
    return reference


class OperationOracle:
    def __init__(self,case):
        self.case=case;self.walk=Oracle(open_case(case));self.legacy=Oracle(case);self.ppm=case["calibration"]["pixelsPerMeter"]

    def assess(self,alternative):
        engine=self.walk;reference=self.case["reference"];items=alternative.get("items",[])
        base=engine.assess(alternative,reference);legacy_errors=self.legacy.physical_errors(items)
        shapes={i["id"]:item_shape(i,self.ppm) for i in items};all_furniture=shapely.union_all(list(shapes.values()))
        free=engine.free & ~shapely.intersects(all_furniture,engine.squares);edges=engine.static_edges & ~shapely.intersects(all_furniture,engine.edge_shapes)
        references={r["id"]:r for r in reference["references"]};searches={key:engine.distances(r["cells"],free,edges) for key,r in references.items()}
        swing_errors=[];front_errors=[];proofs=[];by_id={i["id"]:i for i in items}
        reviewed=[door for door in self.case["plan"].get("doors",[]) if swing_parameters(door)]
        for item in items:
            shape=shapes[item["id"]];front=front_shape(item,self.ppm)
            for door in reviewed:
                margin=max(door["swing"]["marginM"],door["swing"]["thicknessM"]/2)*self.ppm
                if sector_intersects(expanded_for_margin(shape,margin),door):swing_errors.append(f"{item['id']}: blocks swing {door['id']}")
                if front is not None and sector_intersects(expanded_for_margin(front,margin),door):front_errors.append(f"{item['id']}: front overlaps swing {door['id']}")
            if front is not None:
                room=engine.rooms.get(item.get("roomId"))
                if room is None or not room.covers(front):front_errors.append(item["id"]+": front outside assigned room/hole")
                for group in ("walls","doors","fixtures"):
                    if any(front.intersection(feature_shape(f)).area>EPS for f in self.case["plan"].get(group,[])):front_errors.append(item["id"]+": front intersects "+group)
                if any(identifier!=item["id"] and front.intersection(other).area>EPS for identifier,other in shapes.items()):front_errors.append(item["id"]+": front blocked by another item")
        for request in reference["serviceRequests"]:
            item=by_id.get(request["itemId"]);proof={"itemId":request["itemId"],"returned":item is not None,"reached":False,"points":[]}
            if item is not None:
                room=engine.rooms.get(item.get("roomId"));front=front_shape(item,self.ppm)
                if room is not None:
                    valid=free & shapely.contains_properly(room,engine.squares)
                    if front is not None:valid &= shapely.contains_properly(front,engine.squares)
                    else:valid &= shapely.distance(engine.points,shapes[item["id"]])<=engine.radius*math.sqrt(2)+engine.step
                    goals=np.flatnonzero(valid);choices=[]
                    ids=request["referenceIds"]
                    if self.case["plan"].get("entryDoorId"):
                        entry=[key for key in ids if references[key].get("doorId")==self.case["plan"]["entryDoorId"]]
                        if entry:ids=entry
                    for ref_id in ids:
                        distance,parent=searches[ref_id];reachable=goals[distance[goals]>=0]
                        if len(reachable):
                            goal=min(reachable,key=lambda n:(int(distance[n]),n));choices.append((int(distance[goal]),ref_id,int(goal),parent))
                    if choices:
                        distance,ref_id,goal,parent=min(choices,key=lambda row:row[:3]);path=[goal]
                        while parent[path[-1]]!=path[-1]:path.append(int(parent[path[-1]]))
                        proof.update(reached=True,referenceId=ref_id,referenceKind=references[ref_id]["kind"],distanceM=distance*engine.step_m,points=[[float(engine.x[n]),float(engine.y[n])] for n in path[::-1]])
                proof["frontConfigured"]=front is not None
            proofs.append(proof)
        alignment=[];wall_gaps=[];window_gaps=[];semantic_matches=semantic_targets=0
        requests={item["id"]:item for item in self.case["furniture"]}
        for item in items:
            room=engine.rooms.get(item.get("roomId"));shape=shapes[item["id"]]
            if room is not None:
                ring=list(room.exterior.coords);segments=[(a,b) for a,b in zip(ring,ring[1:]) if math.dist(a,b)>=self.ppm*.65]
                if segments:
                    a,b=min(segments,key=lambda edge:shape.distance(LineString(edge)));angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]));delta=abs((item.get("rotation",0)-angle)%90);alignment.append(min(delta,90-delta));wall_gaps.append(shape.distance(room.boundary)/self.ppm)
                original=requests[item["id"]]
                if not original.get("roomId") and item["type"] in ("bed","sofa"):
                    semantic_targets+=1;label=next(r.get("name","") for r in self.case["plan"]["rooms"] if r["id"]==item["roomId"]);semantic_matches+=label=={"bed":"Bedroom","sofa":"Living room"}[item["type"]]
            if item.get("preference")=="near window" and self.case["plan"].get("windows"):
                window_gaps.append(shape.distance(shapely.union_all([feature_shape(w) for w in self.case["plan"]["windows"]]))/self.ppm)
        reached=sum(p["reached"] for p in proofs);errors=legacy_errors+base["geometryErrors"]+swing_errors+front_errors
        door_ok=all(t["reached"] for t in base["doorTasks"])
        eligible=not errors and not base["displayedRouteErrors"] and door_ok
        return {"requested":len(self.case["furniture"]),"placed":len(items),"legacyGeometryErrors":legacy_errors,"swingErrors":swing_errors,"frontErrors":front_errors,"geometryErrors":base["geometryErrors"],"routeErrors":base["displayedRouteErrors"],"doorTasks":base["doorTasks"],"doorTasksPreserved":door_ok,"servedFronts":reached,"operationalPlaced":reached if eligible else 0,"operationallyFeasible":eligible and reached==len(items),"proofs":proofs,"reviewedSwings":len(reviewed),"unreviewedDoors":len(self.case["plan"].get("doors",[]))-len(reviewed),"wallAlignmentErrorDeg":sum(alignment)/len(alignment) if alignment else None,"boundaryGapM":sum(wall_gaps)/len(wall_gaps) if wall_gaps else None,"windowGapM":sum(window_gaps)/len(window_gaps) if window_gaps else None,"semanticPreferenceMatches":semantic_matches,"semanticPreferenceTargets":semantic_targets}
