"""Convert connected wall edges into mask-supported physical planner obstacles."""
from copy import deepcopy
import cv2,numpy as np,shapely
from shapely.geometry import Polygon,LineString,box
from shapely.affinity import scale
from shapely.ops import unary_union

MODEL_ID="room-planner-refined-graph-v1"


def polygons(shape):
    """Keep polygonal parts after robust union/clipping; never turn holes solid."""
    if shape.is_empty:return []
    if shape.geom_type=="Polygon":return [shape]
    return [p for g in getattr(shape,"geoms",[]) for p in polygons(g)]


def feature_shape(feature):
    return shapely.make_valid(Polygon(feature["polygon"],feature.get("holes",[])))


def features(shape,prefix="graph-wall"):
    rows=[]
    for polygon in sorted(polygons(shape),key=lambda p:(p.bounds,p.area)):
        if polygon.area<=1e-9:continue
        rows.append({"id":prefix+"-"+str(len(rows)+1),"classId":2,"name":"Wall",
            "polygon":[list(p) for p in list(polygon.exterior.coords)[:-1]],
            "holes":[[list(p) for p in list(r.coords)[:-1]] for r in polygon.interiors],
            "geometryMethod":"Union of existing mask contours and exact-mask-supported graph strips"})
    return rows


def mask_cells(mask):
    """Union horizontal pixel runs. Pixel centers match the neural graph grid."""
    rectangles=[]
    for y,row in enumerate(np.asarray(mask,dtype=bool)):
        padded=np.pad(row.astype("int8"),(1,1));change=np.diff(padded)
        for first,last in zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)):
            rectangles.append(box(first-.5,y-.5,last-.5,y+.5))
    return unary_union(rectangles)


def graph_constraints(base_walls,room_mask,icon_mask,graph,image_size):
    """No truth, assumed physical scale, new wall label or learned width is used."""
    height,width=graph["workSize"]["height"],graph["workSize"]["width"]
    wall=cv2.resize((room_mask==2).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    opening=cv2.resize(np.isin(icon_mask,(1,2)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    protected=cv2.dilate(opening,np.ones((3,3),np.uint8)).astype(bool)
    support=mask_cells(wall&~protected)
    nodes={n["id"]:n for n in graph["nodes"]}
    strips=[];accepted=0
    for edge in graph["edges"]:
        first,last=nodes[edge["first"]]["point"],nodes[edge["last"]]["point"]
        if not np.allclose([first,last],edge["points"],atol=0,rtol=0):raise ValueError("Graph endpoint mismatch")
        estimated=float(edge["widthWorkPixels"])
        if not np.isfinite(estimated) or estimated<=0:raise ValueError("Invalid image-space wall width")
        ribbon=LineString([first,last]).buffer(max(1.,estimated)/2,cap_style=2,join_style=2)
        clipped=ribbon.intersection(support)
        if clipped.area>1e-9:strips.append(clipped);accepted+=1
    extra_work=unary_union(strips);sx=image_size["width"]/width;sy=image_size["height"]/height
    extra=scale(extra_work,xfact=sx,yfact=sy,origin=(0,0)).intersection(box(0,0,image_size["width"],image_size["height"]))
    existing=unary_union([feature_shape(w) for w in base_walls if w.get("classId")==2])
    joined=unary_union([existing,extra])
    unchanged=[deepcopy(w) for w in base_walls if w.get("classId")!=2]
    walls=deepcopy(base_walls) if extra.difference(existing).area<=1e-9 else features(joined)+unchanged
    projected={"nodes":[{**deepcopy(n),"point":[n["point"][0]*sx,n["point"][1]*sy]} for n in graph["nodes"]],
        "edges":[{**deepcopy(e),"points":[[p[0]*sx,p[1]*sy] for p in e["points"]]} for e in graph["edges"]],
        "workSize":deepcopy(graph["workSize"]),"coordinateSystem":"Original image pixels; widthWorkPixels remains in work-grid pixels",
        "physicalScaleInferred":False}
    metadata={"graphEdges":len(graph["edges"]),"supportedEdges":accepted,"graphNodes":len(graph["nodes"]),
        "supplementalAreaImagePixels":float(extra.difference(existing).area),
        "combinedWallAreaImagePixels":float(joined.area),
        "graphStripAreaWorkPixels":float(extra_work.area),
        "graphStripAreaOutsidePredictedWallSupport":float(extra_work.difference(support).area),
        "protectedOpeningDilationWorkPixels":1,"wallMasksChangedByThisExport":False,
        "scope":"Graph strips are intersected with exact predicted class2 pixel cells and exclude dilated predicted openings. Existing contour walls/railing are retained. Widths are segmentation-derived image estimates, not physical measurements."}
    return walls,projected,metadata
