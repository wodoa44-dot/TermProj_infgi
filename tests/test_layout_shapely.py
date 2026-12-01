"""Independent exact-polygon oracle for actual optimizer outputs.

Generate docs/layout_validation.json using node scripts/validate_layouts.cjs.
Shapely performs all containment/intersection independently of optimizer.js.
No claim about ground-truth furniture-layout quality or field scale is made.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from shapely import make_valid
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union

ROOT=Path(__file__).resolve().parents[1]


def region(feature):
    shape=Polygon(feature["polygon"],feature.get("holes",[]))
    return shape if shape.is_valid else make_valid(shape)


def footprint(item,ppm):
    angle=math.radians(item.get("rotation",0))
    ca,sa=math.cos(angle),math.sin(angle)
    half_width,half_depth=item["widthM"]*ppm/2,item["depthM"]*ppm/2
    return Polygon([(item["x"]+dx*ca-dy*sa,item["y"]+dx*sa+dy*ca)
        for dx,dy in [(-half_width,-half_depth),(half_width,-half_depth),(half_width,half_depth),(-half_width,half_depth)]])


def assess(case):
    plan=case["plan"];ppm=case["calibration"]["pixelsPerMeter"]
    rooms={r["id"]:region(r) for r in plan["rooms"]}
    solids=[(group,region(r)) for group in ["walls","doors","fixtures"] for r in plan.get(group,[])]
    valid_areas=unary_union([region(r) for r in plan["rooms"]+plan.get("doors",[])])
    walking_solids=unary_union([region(r) for group in ["walls","fixtures"] for r in plan.get(group,[])])
    invalid_model_regions=sum(not Polygon(r["polygon"],r.get("holes",[])).is_valid
        for group in ["rooms","walls","doors","fixtures"] for r in plan.get(group,[]))
    checks=[]
    for alternative in case["alternatives"]:
        errors=[];shapes=[]
        for item in alternative["items"]:
            shape=footprint(item,ppm)
            room=rooms[item["roomId"]]
            if not room.contains(shape) or shape.distance(room.boundary)<=1e-6:
                errors.append(item["id"]+": strict room containment failed")
            for label,solid in solids:
                if shape.intersects(solid):errors.append(item["id"]+": exact intersection with "+label)
            for previous_id,previous in shapes:
                if shape.intersects(previous):errors.append(item["id"]+": intersects "+previous_id)
            shapes.append((item["id"],shape))
        # Independently examine complete continuous-width route corridors.
        # This oracle caught the earlier corner-sampling shortcut; the current
        # optimizer must pass it for both actual and synthetic test cases.
        radius=alternative["navigation"]["walkwayM"]*ppm/2
        free=valid_areas.difference(walking_solids)
        if shapes:free=free.difference(unary_union([shape for _,shape in shapes]))
        routes=alternative["navigation"]["routes"]
        route_violations=[]
        for i,points in enumerate(routes):
            if len(points)<2:continue
            corridor=LineString(points).buffer(radius,cap_style=2,join_style=2)
            outside=corridor.difference(free)
            if outside.area>1e-6:
                route_violations.append({"route_index":i,"outside_clearance_area_m2":round(outside.area/ppm**2,8)})
        checks.append({"objective":alternative["objective"],"placed":len(shapes),"hard_constraint_errors":errors,
            "hard_constraints_valid":not errors,"routes_examined":sum(len(p)>1 for p in routes),
            "continuous_clearance_route_violations":route_violations})
    return {"case":case["id"],"oracle":"Shapely2 exact polygons; independent rotation and GEOS predicates",
        "invalid_predicted_regions_repaired_for_diagnostics":invalid_model_regions,"alternatives":checks}


def test_exact_geometry_oracle():
    report=json.loads((ROOT/"docs/layout_validation.json").read_text(encoding="utf-8"))
    results=[assess(case) for case in report["cases"]]
    (ROOT/"docs/layout_oracle.json").write_text(json.dumps({"results":results,
      "navigation_note":"Independent continuous route-width oracle; current returned paths must pass exact corridor containment. The finite grid can miss feasible routes, and physical accuracy still depends on predicted geometry and corrected scale. No accessibility certification or learned layout quality is claimed."},indent=2),encoding="utf-8")
    assert any(x["case"]=="synthetic-oracle" and x["alternatives"] for x in results)
    for result in results:
        for alternative in result["alternatives"]:
            assert alternative["hard_constraints_valid"],(result["case"],alternative)
            assert not alternative["continuous_clearance_route_violations"],(result["case"],alternative)


def test_oracle_rejects_invalid_reference_layouts():
    """Ensure the independent oracle detects boundary, hole, fixture and overlap."""
    rectangle=lambda x,y,w,h:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
    plan={"rooms":[{"id":"room","polygon":rectangle(0,0,600,500),"holes":[rectangle(200,200,50,50)]}],
          "walls":[],"doors":[{"polygon":rectangle(275,0,70,25)}],"fixtures":[{"polygon":rectangle(10,200,60,80)}]}
    basic={"id":"item","roomId":"room","widthM":1,"depthM":1,"rotation":0}
    invalid_sets=[
        [{**basic,"x":10,"y":10}],
        [{**basic,"x":225,"y":225}],
        [{**basic,"x":40,"y":240}],
        [{**basic,"x":580,"y":300,"rotation":45}],
        [{**basic,"x":350,"y":300},{**basic,"id":"other","x":370,"y":310}],
    ]
    for items in invalid_sets:
        case={"id":"deliberately-invalid","plan":plan,"calibration":{"pixelsPerMeter":100},
              "alternatives":[{"objective":"oracle-check","items":items,"navigation":{"walkwayM":.5,"routes":[]}}]}
        assert not assess(case)["alternatives"][0]["hard_constraints_valid"]


if __name__=="__main__":
    test_exact_geometry_oracle()
    test_oracle_rejects_invalid_reference_layouts()
    print("PASS: independent exact geometry of12 returned layouts and5 deliberately invalid reference layouts; continuous route-clearance diagnostics recorded")
