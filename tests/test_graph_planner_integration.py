"""Graph-to-obstacle contracts, including actual unchanged JS placement checks."""
import json,subprocess
from copy import deepcopy
import numpy as np,pytest
from shapely.geometry import Point,box
from shapely.ops import unary_union
from floorplan_backend.graph_planner_integration.geometry import graph_constraints,feature_shape,mask_cells


def example():
    rooms=np.zeros((40,50),np.uint8);rooms[20,5:45]=2
    icons=np.zeros_like(rooms)
    graph={"workSize":{"width":50,"height":40},"nodes":[{"id":0,"point":[5.,20.],"degree":1},{"id":1,"point":[44.,20.],"degree":1}],
        "edges":[{"id":0,"first":0,"last":1,"points":[[5.,20.],[44.,20.]],"widthWorkPixels":1.,"score":.8}]}
    return rooms,icons,graph


def test_graph_constraints_retain_a_thin_wall_and_do_not_mutate_inputs():
    rooms,icons,graph=example();old=deepcopy(graph)
    walls,projected,m=graph_constraints([],rooms,icons,graph,{"width":500,"height":400})
    actual=unary_union([feature_shape(w) for w in walls])
    assert actual.covers(Point(250,200)) and m["supplementalAreaImagePixels"]>0
    assert m["graphStripAreaOutsidePredictedWallSupport"]==0 and not m["wallMasksChangedByThisExport"]
    assert projected["nodes"][1]["point"]==[440.,200.] and graph==old


def test_opening_clip_removes_the_whole_protected_pixel_band():
    rooms,icons,graph=example();icons[20,24:27]=1
    walls,_,m=graph_constraints([],rooms,icons,graph,{"width":50,"height":40})
    actual=unary_union([feature_shape(w) for w in walls])
    assert actual.intersection(box(23-.5,19-.5,28-.5,22-.5)).area==0
    assert m["supportedEdges"]==1


def test_unsupported_graph_adds_nothing_and_keeps_existing_features_exactly():
    rooms,icons,graph=example();rooms[:]=0
    base=[{"id":"existing","classId":2,"polygon":[[0,0],[2,0],[2,2],[0,2]],"holes":[]}]
    walls,_,m=graph_constraints(base,rooms,icons,graph,{"width":50,"height":40})
    assert walls==base and m["supplementalAreaImagePixels"]==0


def test_zero_graph_preserves_existing_holes_and_railing():
    rooms,icons,graph=example();graph.update(nodes=[],edges=[])
    base=[{"id":"hole","classId":2,"polygon":[[0,0],[10,0],[10,10],[0,10]],
        "holes":[[[3,3],[7,3],[7,7],[3,7]]]},{"id":"rail","classId":8,"polygon":[[0,30],[1,30],[1,35],[0,35]]}]
    walls,_,_=graph_constraints(base,rooms,icons,graph,{"width":50,"height":40})
    assert walls==base and not feature_shape(walls[0]).covers(Point(5,5))


def test_anisotropic_mapping_keeps_image_coordinate_system_explicit():
    rooms,icons,graph=example()
    walls,p,m=graph_constraints([],rooms,icons,graph,{"width":100,"height":120})
    assert p["nodes"][0]["point"]==[10.,60.]
    assert "widthWorkPixels remains" in p["coordinateSystem"] and not p["physicalScaleInferred"]
    assert all(feature_shape(w).is_valid for w in walls)


@pytest.mark.parametrize("bad",[-1,0,float("nan")])
def test_invalid_widths_are_rejected(bad):
    rooms,icons,graph=example();graph["edges"][0]["widthWorkPixels"]=bad
    with pytest.raises(ValueError):graph_constraints([],rooms,icons,graph,{"width":50,"height":40})


def test_graph_endpoint_ids_must_match_geometry():
    rooms,icons,graph=example();graph["edges"][0]["points"][0][0]+=1
    with pytest.raises(ValueError):graph_constraints([],rooms,icons,graph,{"width":50,"height":40})


def test_pixel_runs_preserve_holes_and_single_pixels():
    mask=np.ones((5,5),bool);mask[2,2]=False
    shape=mask_cells(mask)
    assert shape.area==24 and not shape.covers(Point(2,2))
    mask[:]=False;mask[1,1]=True;assert mask_cells(mask).area==1


def test_real_optimizer_uses_graph_for_footprint_and_front_space():
    rooms,icons,graph=example()
    walls,_,_=graph_constraints([],rooms,icons,graph,{"width":500,"height":400})
    plan={"imageSize":{"width":500,"height":400},"rooms":[{"id":"room","polygon":[[0,0],[500,0],[500,400],[0,400]]}],
        "walls":[],"doors":[],"windows":[],"fixtures":[]}
    item={"id":"desk","type":"desk","roomId":"room","x":250,"y":100,"widthM":.6,"depthM":.6,"rotation":0,
        "usage":{"enabled":True,"frontSide":"bottom","widthM":.6,"depthM":1.}}
    payload={"plan":plan,"walls":walls,"item":item}
    code="""const fs=require('node:fs'),O=require('./dist/optimizer.js'),d=JSON.parse(fs.readFileSync(0,'utf8'));
const before=O.validate(d.plan,[d.item],100,{navigation:false});d.plan.walls=d.walls;
const front=O.validate(d.plan,[d.item],100,{navigation:false});d.item.y=200;
const footprint=O.validate(d.plan,[d.item],100,{navigation:false});
process.stdout.write(JSON.stringify({before,front,footprint}));"""
    result=json.loads(subprocess.check_output(["node","-e",code],input=json.dumps(payload),text=True))
    assert result["before"]["valid"] and not result["front"]["valid"] and not result["footprint"]["valid"]
    assert any("front-use zone intersects walls" in e for e in result["front"]["errors"])
    assert any("intersects walls" in e for e in result["footprint"]["errors"])
