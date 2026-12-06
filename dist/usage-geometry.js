/* Reviewed door operation and directional furniture-use geometry.
 * These are explicit user dimensions, not neural predictions or building rules.
 */
(function(root,factory){
  const clipping=typeof module==="object"&&module.exports?require("./vendor/polygon-clipping.umd.min.js"):root.polygonClipping;
  const api=factory(clipping);
  if(typeof module==="object"&&module.exports)module.exports=api;else root.UsageGeometry=api;
})(typeof globalThis!=="undefined"?globalThis:this,function(clipping){
  "use strict";
  const EPS=1e-7,points=feature=>Array.isArray(feature)?feature:feature.polygon||[];
  const rings=feature=>[points(feature),...(feature.holes||[])];
  const rect=(x0,y0,x1,y1)=>[[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
  const boundCache=new WeakMap();
  function bounds(polygon){if(!boundCache.has(polygon))boundCache.set(polygon,{x0:Math.min(...polygon.map(p=>p[0])),x1:Math.max(...polygon.map(p=>p[0])),y0:Math.min(...polygon.map(p=>p[1])),y1:Math.max(...polygon.map(p=>p[1]))});return boundCache.get(polygon);}
  function disjoint(a,b){return Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0)<=EPS||Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0)<=EPS;}
  function transform(local,item,ppm){
    const angle=(item.rotation??0)*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
    return local.map(([x,y])=>[item.x+ppm*(x*c-y*s),item.y+ppm*(x*s+y*c)]);
  }
  function footprint(item,ppm){return transform(rect(-item.widthM/2,-item.depthM/2,item.widthM/2,item.depthM/2),item,ppm);}
  function frontError(item){
    const use=item.usage;if(!use||use.enabled===false)return null;
    if(use.enabled!==true||!["bottom","top","left","right"].includes(use.frontSide)||![use.widthM,use.depthM].every(Number.isFinite)||use.widthM<.3||use.widthM>5||use.depthM<.3||use.depthM>3)return `${item.id}: use a valid front side, width0.3–5m and depth0.3–3m.`;
    return null;
  }
  function frontZone(item,ppm){
    if(item.usage?.enabled!==true||frontError(item))return null;
    const use=item.usage,half=use.widthM/2,w=item.widthM/2,d=item.depthM/2;
    const local={bottom:rect(-half,d,half,d+use.depthM),top:rect(-half,-d-use.depthM,half,-d),left:rect(-w-use.depthM,-half,-w,half),right:rect(w,-half,w+use.depthM,half)}[use.frontSide];
    return {id:`front-${item.id}`,polygon:transform(local,item,ppm),itemId:item.id};
  }
  function convexHull(vertices){
    const unique=[...new Map(vertices.map(p=>[p.join(":"),p])).values()].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
    const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    const half=items=>{const hull=[];for(const p of items){while(hull.length>1&&cross(hull.at(-2),hull.at(-1),p)<=0)hull.pop();hull.push(p);}return hull;};
    return [...half(unique).slice(0,-1),...half([...unique].reverse()).slice(0,-1)];
  }
  function positiveOverlap(a,b){
    if(disjoint(bounds(a),bounds(b)))return false;
    // Separating axes are exact for these convex rectangles/sweep hulls.
    // Shared front-zone boundaries are allowed; positive area is forbidden.
    for(const polygon of [a,b])for(let index=0;index<polygon.length;index++){
      const p=polygon[index],q=polygon[(index+1)%polygon.length],axis=[p[1]-q[1],q[0]-p[0]],length=Math.hypot(...axis);
      if(length<EPS)continue;
      const first=a.map(v=>(v[0]*axis[0]+v[1]*axis[1])/length),second=b.map(v=>(v[0]*axis[0]+v[1]*axis[1])/length);
      if(Math.min(Math.max(...first),Math.max(...second))-Math.max(Math.min(...first),Math.min(...second))<=EPS)return false;
    }
    return true;
  }
  function ringArea(polygon){return Math.abs(polygon.reduce((sum,p,index)=>{const q=polygon[(index+1)%polygon.length];return sum+p[0]*q[1]-q[0]*p[1];},0))/2;}
  function area(multi){return multi.reduce((sum,polygon)=>sum+ringArea(polygon[0])-polygon.slice(1).reduce((s,h)=>s+ringArea(h),0),0);}
  function collision(shape,feature){return !disjoint(bounds(shape),bounds(points(feature)))&&area(clipping.intersection([shape],rings(feature)))>EPS;}
  function covered(shape,features){
    if(!features.length)return false;
    if(features.length===1){const b=bounds(shape),outer=points(features[0]),r=bounds(outer);if(b.x0<r.x0-EPS||b.y0<r.y0-EPS||b.x1>r.x1+EPS||b.y1>r.y1+EPS)return false;if(!features[0].holes?.length&&outer.length===4&&Math.abs(ringArea(outer)-(r.x1-r.x0)*(r.y1-r.y0))<=EPS)return true;}
    return area(clipping.difference([shape],clipping.union(...features.map(rings))))<=EPS;
  }
  function doorGeometry(door,ppm){
    const swing=door.swing;if(!swing||swing.reviewed!==true)return null;
    const coordinate=value=>Array.isArray(value)&&value.length===2&&value.every(Number.isFinite);
    if(!coordinate(swing.hinge)||!coordinate(swing.closedTip)||!Number.isFinite(swing.sweepDeg)||Math.abs(swing.sweepDeg)<5||Math.abs(swing.sweepDeg)>180||!Number.isFinite(swing.marginM)||swing.marginM<0||swing.marginM>.3||!Number.isFinite(swing.thicknessM)||swing.thicknessM<.01||swing.thicknessM>.15)return {error:`${door.id}: invalid reviewed hinge, tip, sweep or clearance dimensions.`};
    const hinge=swing.hinge,dx=swing.closedTip[0]-hinge[0],dy=swing.closedTip[1]-hinge[1],radius=Math.hypot(dx,dy);
    if(!Number.isFinite(ppm)||ppm<=0||radius/ppm<.2||radius/ppm>3)return {error:`${door.id}: reviewed leaf length must be0.2–3m at the measured scale.`};
    const start=Math.atan2(dy,dx),sweep=swing.sweepDeg*Math.PI/180,steps=Math.ceil(Math.abs(swing.sweepDeg)/2),delta=sweep/steps;
    const polar=(angle,length=radius)=>[hinge[0]+length*Math.cos(angle),hinge[1]+length*Math.sin(angle)];
    // Intersections of adjacent circle tangents circumscribe each arc interval;
    // chord-only sampling would underestimate the physical swept disk sector.
    const boundary=[hinge,polar(start)];
    for(let k=0;k<steps;k++)boundary.push(polar(start+(k+.5)*delta,radius/Math.cos(delta/2)));
    boundary.push(polar(start+sweep));
    const core={polygon:convexHull(boundary)},margin=Math.max(swing.marginM,swing.thicknessM/2)*ppm;
    const reserve={polygon:convexHull(core.polygon.flatMap(([x,y])=>rect(x-margin,y-margin,x+margin,y+margin)))};
    const end=polar(start+sweep),normal=[-(end[1]-hinge[1])/radius,(end[0]-hinge[0])/radius],half=swing.thicknessM*ppm/2;
    const leaf={polygon:[[hinge[0]+normal[0]*half,hinge[1]+normal[1]*half],[end[0]+normal[0]*half,end[1]+normal[1]*half],[end[0]-normal[0]*half,end[1]-normal[1]*half],[hinge[0]-normal[0]*half,hinge[1]-normal[1]*half]]};
    return {doorId:door.id,hinge,closedTip:swing.closedTip,openTip:end,radiusM:radius/ppm,core,reserve,leaf};
  }
  function prepare(plan,ppm){
    const doors=[],errors=[],floor=[...(plan.rooms||[]),...(plan.doors||[])];let unreviewedDoors=0;
    if(plan.entryDoorId&&!(plan.doors||[]).some(door=>door.id===plan.entryDoorId))errors.push("The selected entrance/reference Door no longer exists. Review the selection.");
    for(const door of plan.doors||[]){
      const geometry=doorGeometry(door,ppm);
      if(!geometry){unreviewedDoors++;continue;}
      if(geometry.error){errors.push(geometry.error);continue;}
      if(!covered(geometry.core.polygon,floor))errors.push(`${door.id}: reviewed door sweep extends outside the supplied floor.`);
      if((plan.fixtures||[]).some(f=>collision(geometry.core.polygon,f)))errors.push(`${door.id}: reviewed door sweep intersects a fixed fixture.`);
      // The marked opening may meet the wall at the hinge/closed leaf. Only
      // positive wall area outside supplied door openings blocks the sweep.
      const walls=(plan.walls||[]).map(rings),openings=(plan.doors||[]).map(rings);
      if(walls.length){const solid=clipping.difference(clipping.union(...walls),clipping.union(...openings));if(area(clipping.intersection([geometry.core.polygon],solid))>EPS)errors.push(`${door.id}: reviewed door sweep intersects a wall outside its opening.`);}
      doors.push(geometry);
    }
    return {doors,errors,unreviewedDoors,active:doors.length>0||errors.length>0};
  }
  function check(plan,items,ppm,prepared=prepare(plan,ppm),cache=new WeakMap()){
    const errors=[...prepared.errors],shapes=items.map(i=>footprint(i,ppm)),fronts=items.map(i=>frontZone(i,ppm));
    items.forEach((item,index)=>{
      const specificationError=frontError(item);if(specificationError){errors.push(specificationError);return;}
      let staticErrors=cache.get(item);
      if(!staticErrors){
        staticErrors=[];
        for(const door of prepared.doors)if(positiveOverlap(shapes[index],door.reserve.polygon))staticErrors.push(`${item.id}: occupies reviewed door swing ${door.doorId}.`);
        const front=fronts[index];
        if(front){
          const rooms=(plan.rooms||[]).filter(room=>!item.roomId||room.id===item.roomId);
          if(!rooms.some(room=>covered(front.polygon,[room])))staticErrors.push(`${item.id}: front-use zone leaves its assigned room or crosses a hole.`);
          for(const group of ["walls","doors","fixtures"])if((plan[group]||[]).some(f=>collision(front.polygon,f)))staticErrors.push(`${item.id}: front-use zone intersects ${group}.`);
          if(prepared.doors.some(d=>positiveOverlap(front.polygon,d.reserve.polygon)))staticErrors.push(`${item.id}: front-use zone overlaps a reviewed door swing.`);
        }
        cache.set(item,staticErrors);
      }
      errors.push(...staticErrors);
      if(fronts[index])items.forEach((other,j)=>{if(j!==index&&positiveOverlap(fronts[index].polygon,shapes[j]))errors.push(`${item.id}: front-use zone is blocked by ${other.id}.`);});
    });
    return {errors:[...new Set(errors)],doorsChecked:prepared.doors.length,unreviewedDoors:prepared.unreviewedDoors,frontsChecked:fronts.filter(Boolean).length,anySideRequests:items.length-fronts.filter(Boolean).length};
  }
  function compatible(first,second,ppm){
    const a=frontZone(first,ppm),b=frontZone(second,ppm);
    return !(a&&positiveOverlap(a.polygon,footprint(second,ppm))||b&&positiveOverlap(b.polygon,footprint(first,ppm)));
  }
  return {frontZone,frontError,doorGeometry,prepare,check,compatible,footprint,positiveOverlap};
});
