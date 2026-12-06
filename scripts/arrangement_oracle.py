"""Independent GEOS walking-square, footprint and fixed-reference oracle.

This benchmark does not import optimizer.js, its score, grid or route search.
Dimensions in actual model plans use an explicitly assumed test scale.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-7


def feature_shape(feature):
    polygon = Polygon(feature["polygon"], feature.get("holes", []))
    return polygon if polygon.is_valid else shapely.make_valid(polygon)


def item_shape(item, ppm):
    angle = math.radians(item.get("rotation", 0))
    ca, sa = math.cos(angle), math.sin(angle)
    w, d = item["widthM"] * ppm / 2, item["depthM"] * ppm / 2
    return Polygon([(item["x"] + x*ca-y*sa, item["y"] + x*sa+y*ca)
                    for x, y in ((-w,-d),(w,-d),(w,d),(-w,d))])


class Oracle:
    """A fixed 0.10 m graph with exact full-footprint node/edge certification."""
    def __init__(self, case, step_m=.1, walkway_m=.5):
        self.case, self.plan = case, case["plan"]
        self.ppm = case["calibration"]["pixelsPerMeter"]
        self.step, self.radius = step_m*self.ppm, walkway_m*self.ppm/2
        self.step_m, self.walkway_m = step_m, walkway_m
        self.rooms = {r["id"]:feature_shape(r) for r in self.plan["rooms"]}
        self.allowed = unary_union([*self.rooms.values(), *[feature_shape(f) for f in self.plan.get("doors", [])]])
        self.solids = unary_union([feature_shape(f) for group in ("walls","fixtures") for f in self.plan.get(group, [])])
        width, height = (self.plan["imageSize"][k] for k in ("width","height"))
        self.nx, self.ny = math.ceil(width/self.step), math.ceil(height/self.step)
        self.x = np.tile((np.arange(self.nx)+.5)*self.step, self.ny)
        self.y = np.repeat((np.arange(self.ny)+.5)*self.step, self.nx)
        r = self.radius
        self.points = shapely.points(self.x,self.y)
        self.squares = shapely.box(self.x-r,self.y-r,self.x+r,self.y+r)
        shapely.prepare(self.allowed); shapely.prepare(self.solids)
        self.free = np.asarray(shapely.contains_properly(self.allowed,self.squares) & ~shapely.intersects(self.solids,self.squares))
        self.edges, self.adj = [], [[] for _ in self.x]
        candidates=[]
        for node in np.flatnonzero(self.free):
            for other in ((node+1 if node%self.nx<self.nx-1 else -1), (node+self.nx if node+self.nx<len(self.x) else -1)):
                if other>=0 and self.free[other]:candidates.append((int(node),int(other)))
        if candidates:
            a,b=np.array(candidates).T
            sweeps=shapely.box(np.minimum(self.x[a],self.x[b])-r,np.minimum(self.y[a],self.y[b])-r,
                               np.maximum(self.x[a],self.x[b])+r,np.maximum(self.y[a],self.y[b])+r)
            valid=shapely.contains_properly(self.allowed,sweeps)&~shapely.intersects(self.solids,sweeps)
            for index in np.flatnonzero(valid):
                left,right=candidates[index];edge=len(self.edges)
                self.edges.append((left,right,sweeps[index]));self.adj[left].append((right,edge));self.adj[right].append((left,edge))
        self.edge_shapes=np.array([e[2] for e in self.edges],dtype=object)
        self.static_edges=np.ones(len(self.edges),dtype=bool)
        self.labels,self.components=self.connected(self.free,self.static_edges)

    def connected(self, free, edges):
        labels=np.full(len(free),-1,dtype=np.int32);groups=[]
        for initial in np.flatnonzero(free):
            if labels[initial]>=0:continue
            queue=deque([int(initial)]);labels[initial]=len(groups);group=[]
            while queue:
                node=queue.popleft();group.append(node)
                for other,edge in self.adj[node]:
                    if edges[edge] and free[other] and labels[other]<0:
                        labels[other]=len(groups);queue.append(other)
            groups.append(group)
        return labels,groups

    def distances(self, starts, free, edges):
        distance=np.full(len(free),-1,dtype=np.int32);parents=np.full(len(free),-1,dtype=np.int32)
        queue=deque()
        for node in starts:
            if free[node] and distance[node]<0:distance[node]=0;parents[node]=node;queue.append(node)
        while queue:
            node=queue.popleft()
            for other,edge in self.adj[node]:
                if edges[edge] and free[other] and distance[other]<0:
                    distance[other]=distance[node]+1;parents[other]=node;queue.append(other)
        return distance,parents

    def prepare_reference(self):
        references=[];unavailable=[]
        for index,door in enumerate(self.plan.get("doors",[])):
            identifier=door.get("id",f"door-{index+1}");shape=feature_shape(door)
            near=np.flatnonzero(self.free & (shapely.distance(self.points,shape)<=self.radius+self.step*1.25))
            groups={}
            for room_id,room in self.rooms.items():
                nodes=near[shapely.contains_properly(room,self.squares[near])]
                for component in sorted(set(int(self.labels[n]) for n in nodes)):
                    cells=tuple(int(n) for n in nodes if self.labels[n]==component)
                    if len(self.components[component])>=3 and cells:
                        groups.setdefault((component,cells),[]).append(room_id)
            if not groups:unavailable.append({"doorId":identifier,"reason":"No original full-width adjacent walking region at the frozen scale/grid."})
            for number,((component,cells),rooms) in enumerate(sorted(groups.items()),1):
                references.append({"id":f"{identifier}:approach-{number}","doorId":identifier,"kind":"door",
                    "component":component,"adjacentRoomIds":rooms,"cells":list(cells)})
        pairs=[];excluded={"differentOriginalComponents":0,"overlappingApproachSets":0}
        for index,source in enumerate(references):
            distance,_=self.distances(source["cells"],self.free,self.static_edges)
            for target in references[index+1:]:
                if source["doorId"]==target["doorId"]:continue
                if source["component"]!=target["component"]:excluded["differentOriginalComponents"]+=1;continue
                steps=min((int(distance[n]) for n in target["cells"] if distance[n]>=0),default=-1)
                if steps==0:excluded["overlappingApproachSets"]+=1;continue
                if steps>0:pairs.append({"id":source["id"]+"->"+target["id"],"a":source["id"],"b":target["id"],"emptyDistanceM":steps*self.step_m})
        service=[]
        for item in self.case["furniture"]:
            room=self.rooms.get(item.get("roomId"));components=set()
            if room is not None:
                nodes=np.flatnonzero(self.free&shapely.contains_properly(room,self.squares))
                components={int(self.labels[n]) for n in nodes}
            refs=[r["id"] for r in references if r["component"] in components]
            if room is not None:
                for component in sorted(components):
                    if any(r["component"]==component and r.get("kind")=="door" for r in references):continue
                    cells=[int(n) for n in nodes if self.labels[n]==component]
                    identifier=f"room-access:{item['roomId']}:{component}"
                    if len(cells)>=3:
                        if not any(r["id"]==identifier for r in references):references.append({"id":identifier,"doorId":None,"kind":"room-access-fallback","component":component,"adjacentRoomIds":[item["roomId"]],"cells":cells})
                        refs.append(identifier)
            refs=sorted(set(refs))
            service.append({"itemId":item["id"],"referenceIds":refs,"status":"available" if refs else "No full-width door/room access reference exists in the original geometry."})
        return {"grid":{"stepM":self.step_m,"walkwayM":self.walkway_m,"nx":self.nx,"ny":self.ny,"nodeCount":len(self.free),"freeNodes":int(self.free.sum())},
            "originalComponentSizes":[len(g) for g in self.components],"references":references,"doorPairs":pairs,
            "unavailableDoors":unavailable,"excludedDoorPairs":excluded,"serviceRequests":service}

    def physical_errors(self,items):
        errors=[];requests={i["id"]:i for i in self.case["furniture"]};seen=set();shapes=[]
        for item in items:
            identifier=item.get("id");request=requests.get(identifier)
            if not request or identifier in seen:errors.append(f"{identifier}: unknown or duplicate request");continue
            seen.add(identifier)
            if not all(isinstance(item.get(k), (int,float)) and math.isfinite(item[k]) for k in ("x","y","widthM","depthM")) or not isinstance(item.get("rotation",0),(int,float)) or not math.isfinite(item.get("rotation",0)):
                errors.append(f"{identifier}: invalid coordinates/dimensions");continue
            if any(item.get(k)!=request.get(k) for k in ("widthM","depthM","type")):errors.append(f"{identifier}: request dimensions/type changed")
            if request.get("locked") and any(item.get(k,0)!=request.get(k,0) for k in ("x","y","rotation")):errors.append(f"{identifier}: locked pose changed")
            if request.get("allowRotation") is False and item.get("rotation",0)!=request.get("rotation",0):errors.append(f"{identifier}: disallowed rotation")
            shape=item_shape(item,self.ppm)
            if request.get("roomId") and request["roomId"] not in self.rooms:
                errors.append(f"{identifier}: requested room does not exist");rooms=[]
            else:rooms=[self.rooms[request["roomId"]]] if request.get("roomId") in self.rooms else list(self.rooms.values())
            if not any(shapely.contains_properly(room,shape) for room in rooms):errors.append(f"{identifier}: footprint outside assigned room or crosses its boundary/hole")
            for group in ("walls","doors","fixtures"):
                if any(shape.intersects(feature_shape(feature)) for feature in self.plan.get(group,[])):errors.append(f"{identifier}: intersects {group}")
            for previous,other in shapes:
                if shape.intersects(other):errors.append(f"{identifier}: intersects {previous}")
            shapes.append((identifier,shape))
        for item in self.case["furniture"]:
            if item.get("locked") and item["id"] not in seen:errors.append(item["id"]+": locked request omitted")
        return errors

    def assess(self,alternative,reference):
        items=alternative.get("items",[]);errors=self.physical_errors(items)
        furniture=unary_union([item_shape(i,self.ppm) for i in items])
        shapely.prepare(furniture)
        free=self.free&~shapely.intersects(furniture,self.squares)
        edges=self.static_edges&~shapely.intersects(furniture,self.edge_shapes)
        refs={r["id"]:r for r in reference["references"]};search={k:self.distances(r["cells"],free,edges) for k,r in refs.items()}
        coverage=[sum(bool(free[n]) for n in r["cells"])/len(r["cells"]) for r in refs.values() if r.get("kind")=="door"]
        tasks=[];route_samples=[];clearances=[];corridors=0
        all_solids=unary_union([self.solids,furniture])
        def reached_path(ref_id,goals):
            nonlocal corridors
            distance,parent=search[ref_id]
            reachable=[int(n) for n in goals if free[n] and distance[n]>=0]
            if not reachable:return None,None
            goal=min(reachable,key=lambda n:(int(distance[n]),n));path=[goal]
            while parent[path[-1]]!=path[-1]:path.append(int(parent[path[-1]]))
            path.reverse();points=[[float(self.x[n]),float(self.y[n])] for n in path]
            line=LineString(points) if len(points)>1 else Point(points[0])
            clearance=2*min(line.distance(self.allowed.boundary),line.distance(all_solids) if not all_solids.is_empty else math.inf)/self.ppm
            clearances.append(clearance);corridors+=1
            if len(route_samples)<6:route_samples.append(points)
            return int(distance[goal])*self.step_m,points
        for task in reference["doorPairs"]:
            length,_=reached_path(task["a"],refs[task["b"]]["cells"])
            tasks.append({**task,"reached":length is not None,"distanceM":length,"stretch":length/task["emptyDistanceM"] if length is not None else None})
        output={i["id"]:i for i in items};service=[];served_items=set()
        for request in reference["serviceRequests"]:
            item=output.get(request["itemId"])
            request_item=next(r for r in self.case["furniture"] if r["id"]==request["itemId"])
            assigned=self.rooms.get(request_item.get("roomId"))
            nearby=np.array([],dtype=int) if item is None or assigned is None else np.flatnonzero(free&shapely.contains_properly(assigned,self.squares)&(shapely.distance(self.points,item_shape(item,self.ppm))<=self.radius*math.sqrt(2)+self.step))
            for ref_id in request["referenceIds"]:
                length,_=reached_path(ref_id,nearby)
                if length is not None:served_items.add(request["itemId"])
                service.append({"id":ref_id+"->"+request["itemId"],"referenceId":ref_id,"kind":refs[ref_id].get("kind"),"itemId":request["itemId"],"reached":length is not None,"distanceM":length})
        # The application may display its own routes; certify those independently.
        internal_errors=[];internal_count=0
        for route_index,points in enumerate(alternative.get("navigation",{}).get("routes",[])):
            for a,b in zip(points,points[1:]):
                sweep=unary_union([box(a[0]-self.radius,a[1]-self.radius,a[0]+self.radius,a[1]+self.radius),box(b[0]-self.radius,b[1]-self.radius,b[0]+self.radius,b[1]+self.radius)]).convex_hull
                internal_count+=1
                if not shapely.contains_properly(self.allowed,sweep) or all_solids.intersects(sweep):
                    internal_errors.append({"route":route_index,"reason":"Full swept walking square is not strictly inside obstacle-free floor area"});break
        reached=sum(t["reached"] for t in tasks);served=sum(t["reached"] for t in service);total=len(tasks)+len(service)
        door_preserved=all(t["reached"] for t in tasks)
        feasible_count=len(served_items) if not errors and not internal_errors and door_preserved else 0
        return {"geometryValid":not errors,"geometryErrors":errors,"placed":len(items),"requested":len(self.case["furniture"]),
            "completion":len(items)/len(self.case["furniture"]),"feasiblePlaced":feasible_count,"feasibleCompletion":feasible_count/len(self.case["furniture"]),
            "allDoorTasksPreserved":door_preserved,"physicallyFeasible":not errors and not internal_errors and door_preserved and len(served_items)==len(items),"doorTasks":tasks,"serviceTasks":service,
            "doorReachability":reached/len(tasks) if tasks else None,"servicePairReachability":served/len(service) if service else None,
            "serviceRequestCoverage":len(served_items)/len(self.case["furniture"]),"taskReachability":(reached+served)/total if total else None,
            "minApproachCoverage":min(coverage) if coverage else None,"meanDoorDetour":sum(t["stretch"] for t in tasks if t["reached"])/reached if reached else None,
            "meanServiceDistanceM":sum(t["distanceM"] for t in service if t["reached"])/served if served else None,
            "minRouteClearanceM":min(clearances) if clearances else None,"independentRoutesCertified":corridors,
            "displayedRouteSegmentsChecked":internal_count,"displayedRouteErrors":internal_errors,"routeSamples":route_samples}


def distinct(a,b,requests,ppm):
    """Match identical furniture copies; ID swaps/square rotations add no layout."""
    grouped=[]
    for items in (a,b):
        groups={}
        for item in items:
            request=requests[item["id"]]
            if request.get("locked"):continue
            key=tuple(request.get(k) for k in ("type","widthM","depthM","roomId","preference","allowRotation"))
            groups.setdefault(key,[]).append(item)
        grouped.append(groups)
    if set(grouped[0])!=set(grouped[1]) or any(len(grouped[0][k])!=len(grouped[1][k]) for k in grouped[0]):return True
    distance=0;count=0
    for key,left in grouped[0].items():
        right=grouped[1][key];cost=[]
        for x in left:
            cost.append([math.hypot(x["x"]-y["x"],x["y"]-y["y"])/ppm+(.3 if abs(x["widthM"]-x["depthM"])>EPS and abs((x.get("rotation",0)-y.get("rotation",0))%180)>EPS else 0) for y in right])
        rows,cols=linear_sum_assignment(cost);distance+=sum(cost[i][j] for i,j in zip(rows,cols));count+=len(left)
    return count>0 and distance/count>=.3-EPS


def assess_run(case,record):
    oracle=Oracle(case);reference=case["reference"]
    assessments=[oracle.assess(a,reference) for a in record.get("result",{}).get("alternatives",[])]
    valid=[i for i,a in enumerate(assessments) if a["geometryValid"] and not a["displayedRouteErrors"]]
    selected=max(valid,key=lambda i:(assessments[i]["feasiblePlaced"],assessments[i]["placed"],assessments[i]["taskReachability"] or 0,-(assessments[i]["meanDoorDetour"] or 1))) if valid else None
    requests={i["id"]:i for i in case["furniture"]};unique=[]
    for index in valid:
        if not assessments[index]["physicallyFeasible"]:continue
        items=record["result"]["alternatives"][index]["items"]
        if all(distinct(items,record["result"]["alternatives"][j]["items"],requests,oracle.ppm) for j in unique):unique.append(index)
    return {"caseId":case["id"],"seed":record["seed"],"partition":case["partition"],"method":record["method"],
        "timedOut":record.get("timedOut",False),"runtimeMs":record.get("runtimeMs"),"work":record.get("work"),
        "alternatives":assessments,"distinctFeasibleAlternatives":len(unique),"representativeIndex":selected,
        "representative":assessments[selected] if selected is not None else None,"firstReturned":assessments[0] if assessments else None,
        "bestPlaced":max((a["placed"] for a in assessments if a["geometryValid"]),default=0),
        "bestFeasiblePlaced":max((a["feasiblePlaced"] for a in assessments if a["geometryValid"]),default=0)}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--partition",choices=["development","holdout"])
    parser.add_argument("--directory",type=Path,default=ROOT/"docs/arrangement_improvement")
    parser.add_argument("--results-dir",type=Path);parser.add_argument("--output",type=Path);args=parser.parse_args()
    if args.results_dir is None:
        if not args.partition:parser.error("Supply --results-dir or --partition")
        args.results_dir=args.directory/args.partition
    destination=args.output or args.results_dir/"oracle.json"
    if destination.exists():raise FileExistsError("Independent oracle output is frozen; choose a new output path")
    cases=json.loads((args.directory/"cases.json").read_text())["cases"]
    rows=[];raw_hashes={};partitions=set()
    for method in ("baseline","candidate"):
        path=args.results_dir/(method+".json")
        report=json.loads(path.read_text())
        raw_hashes[method]=hashlib.sha256(path.read_bytes()).hexdigest()
        for record in report["runs"]:
            case=next(c for c in cases if c["id"]==record["caseId"])
            partitions.add(case["partition"])
            rows.append(assess_run(case,record));print(f"Independent {method} geometry/routes: {record['caseId']} seed{record['seed']}",flush=True)
    if len(partitions)!=1:raise ValueError("An oracle report must contain exactly one fixed partition")
    if args.partition and args.partition not in partitions:raise ValueError("Input results disagree with requested partition")
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    metadata={"schemaVersion":1,"partition":next(iter(partitions)),"protocolSha256":digest(args.directory/"protocol.json"),
        "casesSha256":digest(args.directory/"cases.json"),"comparisonSha256":digest(args.results_dir/"comparison.json"),"rawReportsSha256":raw_hashes,
        "sourceSha256":{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in (Path(__file__),Path(__file__).with_name("prepare_arrangement_cases.py"))},
        "scope":"Independent GEOS footprints and .10m full-square/swept-edge route graph; known/assumed scales, not ergonomic ground truth","runs":rows}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":main()
