/* Deterministic, bounded furniture search. Polygon clipping is bundled locally. */
(function (root, factory) {
  const clipping = typeof module === "object" && module.exports ? require("./vendor/polygon-clipping.umd.min.js") : root.polygonClipping;
  const usage = typeof module === "object" && module.exports ? require("./usage-geometry.js") : root.UsageGeometry;
  const architecture = typeof module === "object" && module.exports ? require("./floorplan-method.js") : root.FloorplanMethod;
  const api = factory(clipping,usage,architecture);
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.LayoutOptimizer = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function (clipping,usage,architecture) {
  "use strict";
  const EPS = 1e-7;
  const poly = f => Array.isArray(f) ? f : f.polygon || [];
  const cross = (a,b,c) => (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  const on = (a,b,p) => Math.abs(cross(a,b,p)) < EPS && p[0]>=Math.min(a[0],b[0])-EPS && p[0]<=Math.max(a[0],b[0])+EPS && p[1]>=Math.min(a[1],b[1])-EPS && p[1]<=Math.max(a[1],b[1])+EPS;
  function intersects(a,b,c,d) {
    const x=cross(a,b,c),y=cross(a,b,d),z=cross(c,d,a),w=cross(c,d,b);
    return x*y < -EPS && z*w < -EPS || on(a,b,c)||on(a,b,d)||on(c,d,a)||on(c,d,b);
  }
  function inside(p, points) {
    let v=false;
    for(let i=0,j=points.length-1;i<points.length;j=i++) {
      if(on(points[j],points[i],p)) return true;
      if((points[i][1]>p[1]) !== (points[j][1]>p[1]) && p[0]<(points[j][0]-points[i][0])*(p[1]-points[i][1])/(points[j][1]-points[i][1])+points[i][0]) v=!v;
    }
    return v;
  }
  const inFeature=(p,f)=>inside(p,poly(f))&&!(f.holes||[]).some(h=>inside(p,h));
  function overlap(a,b) {
    return a.some((p,i)=>b.some((q,j)=>intersects(p,a[(i+1)%a.length],q,b[(j+1)%b.length])))||inside(a[0],b)||inside(b[0],a);
  }
  function hits(shape,f) {
    const outer=poly(f); if(outer.length<3)return false;
    return shape.some(p=>inFeature(p,f))||outer.some(p=>inside(p,shape))||[outer,...(f.holes||[])].some(b=>shape.some((p,i)=>b.some((q,j)=>intersects(p,shape[(i+1)%shape.length],q,b[(j+1)%b.length]))));
  }
  function corners(item,ppm,pad=0) {
    const a=(item.rotation??0)*Math.PI/180,c=Math.cos(a),s=Math.sin(a),w=item.widthM*ppm/2+pad,d=item.depthM*ppm/2+pad;
    return [[-w,-d],[w,-d],[w,d],[-w,d]].map(([x,y])=>[item.x+x*c-y*s,item.y+x*s+y*c]);
  }
  function contained(shape,f) {
    if(!shape.every(p=>inFeature(p,f)))return false;
    // Check complete edges: four corners alone miss concave notches and holes.
    const boundaries=[poly(f),...(f.holes||[])];
    if(boundaries.some(b=>shape.some((p,i)=>b.some((q,j)=>intersects(p,shape[(i+1)%shape.length],q,b[(j+1)%b.length])))))return false;
    return !(f.holes||[]).some(h=>inside(h[0],shape));
  }
  function validate(plan,items,ppm,options={}) {
    const errors=[];
    if(options.grid?.stats)options.grid.stats.validateCalls++;
    if(!Number.isFinite(ppm)||ppm<=0)return {valid:false,errors:["A measured scale is required."]};
    const rooms=plan.rooms||[], shapes=items.map(i=>corners(i,ppm));
    items.forEach((item,k)=>{
      if(![item.x,item.y,item.widthM,item.depthM,item.rotation??0].every(Number.isFinite)||item.widthM<=0||item.depthM<=0) {errors.push(`${item.id}: invalid dimensions or coordinates`);return;}
      const shape=shapes[k];
      if(!rooms.some(r=>(!item.roomId||r.id===item.roomId)&&contained(shape,r))) errors.push(`${item.id}: outside its room or crosses an exterior/hole`);
      for(const group of ["walls","doors","fixtures"])if((plan[group]||[]).some(f=>hits(shape,f)))errors.push(`${item.id}: intersects ${group}`);
      if(shape.some(([x,y])=>x<0||y<0||x>plan.imageSize.width||y>plan.imageSize.height))errors.push(`${item.id}: outside image`);
      for(let j=0;j<k;j++)if(overlap(shape,shapes[j]))errors.push(`${item.id}: overlaps ${items[j].id}`);
    });
    if(errors.length)return {valid:false,errors,footprintsValid:false};
    const operation=usage.check(plan,items,ppm,options.grid?.operation,options.grid?.usageCache);
    if(operation.errors.length)return {valid:false,errors:operation.errors,footprintsValid:true,operation};
    if(options.navigation!==false) {
      const nav=navigate(plan,items,ppm,options.walkwayM||.5,options.grid);
      errors.push(...nav.errors);
      return {valid:!errors.length,errors,navigation:nav,footprintsValid:true,operation};
    }
    return {valid:!errors.length,errors};
  }
  function bounds(points) {
    return {x0:Math.min(...points.map(p=>p[0])),y0:Math.min(...points.map(p=>p[1])),x1:Math.max(...points.map(p=>p[0])),y1:Math.max(...points.map(p=>p[1]))};
  }
  const rectangle=(x0,y0,x1,y1)=>[[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
  const boxesOverlap=(a,b)=>a.x0<=b.x1&&a.x1>=b.x0&&a.y0<=b.y1&&a.y1>=b.y0;
  function walkingRegions(plan,operation) {
    if(!clipping)throw Error("The bundled polygon-clipping runtime did not load. Reload the complete application.");
    const rings=f=>[poly(f),...(f.holes||[])].map(r=>r.map(p=>[p[0],p[1]]));
    const regions=[...(plan.rooms||[]),...(plan.doors||[])].filter(f=>poly(f).length>=3).map(rings);
    const blocked=[...(plan.walls||[]),...(plan.fixtures||[]),...(operation?.doors||[]).map(door=>door.leaf)].filter(f=>poly(f).length>=3).map(rings);
    if(!regions.length)return [];
    // Boolean union removes room/door seams before complete-footprint tests.
    // The local MIT library resolves self-touching contours using non-zero fill.
    const joined=clipping.union(...regions);
    const available=blocked.length?clipping.difference(joined,clipping.union(...blocked)):joined;
    return available.map(p=>({polygon:p[0],holes:p.slice(1),bounds:bounds(p[0])}));
  }
  function coveredByWalkingRegion(shape,regions) {
    const box=bounds(shape);
    return regions.some(r=>box.x0>=r.bounds.x0&&box.y0>=r.bounds.y0&&box.x1<=r.bounds.x1&&box.y1<=r.bounds.y1&&contained(shape,r));
  }
  function makeGrid(plan,ppm,walkwayM,spacingM=.16) {
    const accessCertification=spacingM<.16,maxAxis=accessCertification?160:90;
    const {width,height}=plan.imageSize,step=Math.max(ppm*spacingM,width/maxAxis,height/maxAxis),nx=Math.ceil(width/step),ny=Math.ceil(height/step);
    const radius=walkwayM*ppm/2,roomAt=new Int16Array(nx*ny).fill(-1),free=new Uint8Array(nx*ny),links=new Uint8Array(nx*ny),points=[],squares=[],edges=[];
    const operation=usage.prepare(plan,ppm),regions=walkingRegions(plan,operation);
    // Test complete squares against the exact union, including irregular edges
    // and holes. Corner/center samples alone can bridge a narrow exterior notch.
    for(let j=0;j<ny;j++)for(let i=0;i<nx;i++) {
      const p=[(i+.5)*step,(j+.5)*step],id=j*nx+i;points.push(p);
      roomAt[id]=(plan.rooms||[]).findIndex(r=>inFeature(p,r));
      const shape=rectangle(p[0]-radius,p[1]-radius,p[0]+radius,p[1]+radius);squares.push({shape,bounds:bounds(shape)});
      free[id]=coveredByWalkingRegion(shape,regions)?1:0;
    }
    // An edge is usable only if the entire swept walking square is clear.
    // Testing both endpoints does not certify clearance along the segment.
    for(let id=0;id<free.length;id++)if(free[id]) {
      const x=id%nx;
      for(const [to,forward,reverse] of [[x<nx-1?id+1:-1,2,1],[id+nx<free.length?id+nx:-1,8,4]])if(to>=0&&free[to]) {
        const p=points[id],q=points[to],shape=rectangle(Math.min(p[0],q[0])-radius,Math.min(p[1],q[1])-radius,Math.max(p[0],q[0])+radius,Math.max(p[1],q[1])+radius);
        if(coveredByWalkingRegion(shape,regions)){links[id]|=forward;links[to]|=reverse;edges.push({from:id,to,forward,reverse,shape,bounds:bounds(shape)});}
      }
    }
    return {nx,ny,step,radius,points,free,roomAt,links,squares,edges,ppm,walkwayM,operation,usageCache:new WeakMap(),accessCertification,stats:{gridBuilds:1,candidateProbes:0,viableCandidates:0,candidateTrials:0,validateCalls:0,navigationCalls:0,navigationCacheHits:0,bfsExpansions:0}};
  }
  function neighbors(grid,id,links) {
    const result=[],flags=links[id];
    if(flags&1)result.push(id-1);if(flags&2)result.push(id+1);if(flags&4)result.push(id-grid.nx);if(flags&8)result.push(id+grid.nx);
    return result;
  }
  function components(grid,free,links=grid.links) {
    const labels=new Int32Array(free.length).fill(-1),groups=[];
    for(let start=0;start<free.length;start++)if(free[start]&&labels[start]<0) {
      const queue=[start],label=groups.length;labels[start]=label;
      for(let at=0;at<queue.length;at++) {
        const id=queue[at];if(grid.stats)grid.stats.bfsExpansions++;
        for(const n of neighbors(grid,id,links))if(free[n]&&labels[n]<0) {labels[n]=label;queue.push(n);}
      }
      groups.push(queue);
    }
    return {labels,groups};
  }
  function flood(grid,free,links,starts) {
    // Multi-source BFS chooses shortest routes between whole access regions,
    // rather than arbitrary first cells in a row-major list.
    const distance=new Int32Array(free.length).fill(-1),parent=new Int32Array(free.length).fill(-1),queue=[];
    for(const id of starts)if(free[id]&&distance[id]<0){distance[id]=0;parent[id]=id;queue.push(id);}
    for(let at=0;at<queue.length;at++) {
      const id=queue[at];if(grid.stats)grid.stats.bfsExpansions++;
      for(const next of neighbors(grid,id,links))if(free[next]&&distance[next]<0){distance[next]=distance[id]+1;parent[next]=id;queue.push(next);}
    }
    return {distance,parent};
  }
  function closestTarget(search,targets) {
    let best=-1;
    for(const id of targets)if(search.distance[id]>=0&&(best<0||search.distance[id]<search.distance[best]||search.distance[id]===search.distance[best]&&id<best))best=id;
    return best;
  }
  function traced(search,goal,grid) {
    if(goal<0)return [];
    const route=[goal];
    while(search.parent[route[route.length-1]]!==route[route.length-1])route.push(search.parent[route[route.length-1]]);
    return route.reverse().map(id=>grid.points[id]);
  }
  function doorAxis(door) {
    const points=poly(door),center=points.reduce((sum,p)=>[sum[0]+p[0]/points.length,sum[1]+p[1]/points.length],[0,0]);
    let vector=[1,0],length=0;
    points.forEach((a,i)=>{const b=points[(i+1)%points.length],dx=b[0]-a[0],dy=b[1]-a[1],size=Math.hypot(dx,dy);if(size>length){length=size;vector=[dx/size,dy/size];}});
    return {center,normal:[-vector[1],vector[0]]};
  }
  function prepareNavigation(plan,grid) {
    if(grid.terminals)return grid.terminals;
    const baseline=grid.baseline||(grid.baseline=components(grid,grid.free)),seenDoors=new Set(),seenRooms=new Set();
    const heat=new Float64Array(grid.free.length),groups=[];
    grid.roomInterior=new Uint8Array(grid.free.length);
    baseline.groups.forEach((cells,groupId)=>{
      if(cells.length<3)return;
      const rooms=[...new Set(cells.map(id=>grid.roomAt[id]).filter(id=>id>=0))].map(index=>({kind:"room",targetId:plan.rooms[index].id,label:plan.rooms[index].name||plan.rooms[index].id,cells:cells.filter(id=>grid.roomAt[id]===index&&contained(grid.squares[id].shape,plan.rooms[index]))})).filter(target=>target.cells.length);
      rooms.forEach(target=>{seenRooms.add(target.targetId);for(const id of target.cells)grid.roomInterior[id]=1;});
      const ports=[];
      (plan.doors||[]).forEach((door,index)=>{
        const axis=doorAxis(door),sides=new Map();
        for(const id of cells)if(grid.roomAt[id]>=0&&grid.roomInterior[id]&&distanceToShape(grid.points[id],poly(door))<=grid.radius+grid.step*1.5) {
          const p=grid.points[id],side=(p[0]-axis.center[0])*axis.normal[0]+(p[1]-axis.center[1])*axis.normal[1]>=0?1:-1,key=grid.roomAt[id]+":"+side;
          if(!sides.has(key))sides.set(key,[]);sides.get(key).push(id);
        }
        for(const [side,near] of sides) {
          seenDoors.add(index);ports.push({kind:"door",doorId:door.id||"door-"+index,targetId:`${door.id||"door-"+index}/approach-${side}`,label:`Door ${index+1}, approach ${side}`,cells:near,sort:[axis.center[0],axis.center[1],side]});
        }
      });
      ports.sort((a,b)=>(b.doorId===plan.entryDoorId)-(a.doorId===plan.entryDoorId)||a.sort[0]-b.sort[0]||a.sort[1]-b.sort[1]||(String(a.sort[2])<String(b.sort[2])?-1:String(a.sort[2])>String(b.sort[2])?1:0));
      if(!rooms.length&&!ports.length)return;
      const mean=cells.reduce((sum,id)=>[sum[0]+grid.points[id][0]/cells.length,sum[1]+grid.points[id][1]/cells.length],[0,0]);
      const anchor=cells.reduce((best,id)=>Math.hypot(grid.points[id][0]-mean[0],grid.points[id][1]-mean[1])<Math.hypot(grid.points[best][0]-mean[0],grid.points[best][1]-mean[1])?id:best,cells[0]);
      const root=ports[0]||{kind:"reference",targetId:`component-${groupId}`,label:"Room reference (no door)",cells:[anchor]};
      const search=flood(grid,grid.free,grid.links,root.cells),entry={groupId,cells,rooms,ports,root,anchor,search};
      // Empty-plan shortest paths are a cheap proposal guide only. Exact
      // walking checks and furnished route quality decide every chosen pose.
      for(const target of [...ports.slice(1),...rooms]) {
        let ids=target.cells;
        if(target.kind==="room")ids=[ids.reduce((best,id)=>Math.hypot(grid.points[id][0]-mean[0],grid.points[id][1]-mean[1])<Math.hypot(grid.points[best][0]-mean[0],grid.points[best][1]-mean[1])?id:best,ids[0])];
        const goal=closestTarget(search,ids);if(goal<0)continue;
        for(let id=goal;;id=search.parent[id]){heat[id]++;if(search.parent[id]===id)break;}
      }
      groups.push(entry);
    });
    grid.terminals={groups,heat,heatTotal:heat.reduce((a,b)=>a+b,0),unavailableDoorCount:(plan.doors||[]).length-seenDoors.size,unavailableRoomCount:(plan.rooms||[]).length-seenRooms.size};
    return grid.terminals;
  }
  function navigate(plan,items,ppm,walkwayM=.5,givenGrid) {
    // Public validation and manual editing use the final, finer graph. Search
    // proposals may explicitly reuse the coarser graph for bounded latency.
    const grid=givenGrid||makeGrid(plan,ppm,walkwayM,.10);grid.stats.navigationCalls++;
    const cacheKey=items.map(i=>[i.id,i.roomId,i.x,i.y,i.widthM,i.depthM,i.rotation??0,JSON.stringify(i.usage||null)].join(":")).sort().join("|");
    if(grid.navigationCache?.has(cacheKey)){grid.stats.navigationCacheHits++;return grid.navigationCache.get(cacheKey);}
    const operation=usage.check(plan,items,ppm,grid.operation,grid.usageCache);
    const free=grid.free.slice(),links=grid.links.slice(),errors=[...operation.errors],terminals=prepareNavigation(plan,grid);
    const furniture=items.map(item=>{const shape=corners(item,ppm);return {shape,bounds:bounds(shape)};});
    for(const item of furniture)grid.squares.forEach((square,id)=>{if(free[id]&&boxesOverlap(square.bounds,item.bounds)&&overlap(square.shape,item.shape))free[id]=0;});
    for(const edge of grid.edges)if(free[edge.from]&&free[edge.to]&&furniture.some(item=>boxesOverlap(edge.bounds,item.bounds)&&overlap(edge.shape,item.shape))) {
      links[edge.from]&=~edge.forward;links[edge.to]&=~edge.reverse;
    }
    const current=components(grid,free,links),assigned=new Map(terminals.groups.map(group=>[group.groupId,[]]));
    // Final service access is any reachable side within the walking-square
    // half-diagonal plus one grid step, with the whole square inside its room.
    // Configured front-use requests instead require complete walking squares
    // inside their reviewed service rectangles, never a substitute side.
    const serviceReach=grid.accessCertification?grid.radius*Math.SQRT2+grid.step:grid.radius+grid.step*1.5;
    items.forEach((item,index)=>{
      const roomIndex=(plan.rooms||[]).findIndex(room=>room.id===item.roomId),shape=furniture[index].shape;
      const front=usage.frontZone(item,ppm);grid.frontCells??=new WeakMap();
      let eligible=null;
      if(front){
        eligible=grid.frontCells.get(item);
        if(!eligible){eligible=new Set(grid.points.map((_,id)=>id).filter(id=>grid.free[id]&&contained(grid.squares[id].shape,front)));grid.frontCells.set(item,eligible);}
      }
      const choices=terminals.groups.map(group=>({group,cells:group.cells.filter(id=>(roomIndex<0||grid.roomAt[id]===roomIndex&&grid.roomInterior[id])&&(eligible?eligible.has(id):distanceToShape(grid.points[id],shape)<=serviceReach))})).filter(choice=>choice.cells.length).sort((a,b)=>b.cells.length-a.cells.length||a.group.groupId-b.group.groupId);
      if(!choices.length){errors.push(`${item.id}: no baseline walking region can reach this furniture footprint.`);return;}
      const choice=choices[0];assigned.get(choice.group.groupId).push({kind:"furniture",targetId:item.id,label:(item.label||item.id)+(front?" / front-use space":""),cells:choice.cells});
    });
    const routes=[],routeDetails=[],coverage=[],accessDistances=[];let emptyDoorDistance=0,furnishedDoorDistance=0,retained=0,original=0,doorRouteTasks=0;
    for(const group of terminals.groups) {
      original+=group.cells.length;
      const targets=[...group.rooms,...group.ports,...assigned.get(group.groupId)].map(target=>({...target,available:target.cells.filter(id=>free[id])}));
      if(targets.some(target=>!target.available.length)){errors.push("A room, door approach or furniture access point has no walking clearance.");coverage.push(0);continue;}
      let common=new Set(targets[0]?.available.map(id=>current.labels[id])||[]);
      for(const target of targets.slice(1)){const labels=new Set(target.available.map(id=>current.labels[id]));common=new Set([...common].filter(label=>labels.has(label)));}
      if(!common.size){errors.push("Furniture disconnects previously reachable rooms, door approaches or access points.");coverage.push(0);continue;}
      const label=[...common].sort((a,b)=>current.groups[b].length-current.groups[a].length||a-b)[0];retained+=current.groups[label].length;
      let starts=group.root.cells.filter(id=>free[id]&&current.labels[id]===label);
      if(!group.ports.length) {
        // A no-door room gets a drawing reference, not a claimed entrance.
        const reference=grid.points[group.anchor],cells=current.groups[label];
        starts=[cells.reduce((best,id)=>Math.hypot(grid.points[id][0]-reference[0],grid.points[id][1]-reference[1])<Math.hypot(grid.points[best][0]-reference[0],grid.points[best][1]-reference[1])?id:best,cells[0])];
      }
      const search=flood(grid,free,links,starts);
      for(const target of targets) {
        const goal=closestTarget(search,target.available.filter(id=>current.labels[id]===label)),points=traced(search,goal,grid),distanceM=goal<0?null:search.distance[goal]*grid.step/ppm;
        if(goal<0){errors.push(`${target.label}: no route from the reference approach.`);continue;}
        if(target.kind==="door") {
          coverage.push(target.cells.filter(id=>free[id]&&current.labels[id]===label).length/target.cells.length);
          const emptyGoal=closestTarget(group.search,target.cells),baselineDistanceM=emptyGoal<0?null:group.search.distance[emptyGoal]*grid.step/ppm;
          if(baselineDistanceM>0){emptyDoorDistance+=baselineDistanceM;furnishedDoorDistance+=distanceM;doorRouteTasks++;}
          if(target.targetId===group.root.targetId)continue;
          routeDetails.push({kind:target.kind,targetId:target.targetId,label:target.label,distanceM,baselineDistanceM,points});
        } else {
          if(target.kind==="furniture"&&group.ports.length)accessDistances.push(distanceM);
          routeDetails.push({kind:target.kind,targetId:target.targetId,label:target.label,distanceM,points});
        }
        routes.push(points);
      }
    }
    if(!terminals.groups.length)errors.push("No traversable grid exists at this scale and walking width.");
    const total=free.reduce((a,b)=>a+b,0),largest=Math.max(0,...current.groups.map(group=>group.length));
    const walkableRetention=original?retained/original:0,doorRouteEfficiency=doorRouteTasks&&furnishedDoorDistance?Math.min(1,emptyDoorDistance/furnishedDoorDistance):null;
    const doorApproachCoverage=coverage.length&&terminals.groups.some(group=>group.ports.length)?Math.min(...coverage):null;
    const meanAccessDistanceM=accessDistances.length?accessDistances.reduce((a,b)=>a+b,0)/accessDistances.length:null;
    const diagonalM=Math.hypot(plan.imageSize.width,plan.imageSize.height)/ppm,accessScore=meanAccessDistanceM===null?null:1/(1+meanAccessDistanceM/diagonalM);
    const terms=[[walkableRetention,.20],[doorRouteEfficiency,.45],[doorApproachCoverage,.25],[accessScore,.10]].filter(([value])=>value!==null),weight=terms.reduce((sum,[,w])=>sum+w,0);
    const quality=errors.length?0:terms.reduce((sum,[value,w])=>sum+value*w,0)/(weight||1);
    const result={errors:[...new Set(errors)],routes,routeDetails,walkwayM,gridStepM:grid.step/ppm,freeAreaM2:total*grid.step**2/ppm**2,connectivity:total?largest/total:0,baselineComponents:terminals.groups.length,quality,doorRouteEfficiency,doorApproachCoverage,walkableRetention,meanAccessDistanceM,doorRouteTasks,unavailableDoorCount:terminals.unavailableDoorCount,unavailableRoomCount:terminals.unavailableRoomCount,
      operation,
      accessCertification:grid.accessCertification?{method:"Full-width final access graph",targetGridStepM:.10,actualGridStepM:grid.step/ppm,maxAnySideDistanceM:serviceReach/ppm,placedRequests:items.length,frontRequests:operation.frontsChecked,passed:!errors.length}:null,
      qualityMethod:"Fixed baseline door-side approach regions; multi-source shortest reference-door routes, minimum approach coverage, fixed-denominator retained walking cells and any-side furniture access. No-door route metrics are unavailable.",
      clearanceMethod:"Complete walking-square and swept-edge polygon containment; furniture intersections checked on cells and edges. Finite grid may miss feasible continuous paths."};
    grid.navigationCache??=new Map();if(grid.navigationCache.size>=128)grid.navigationCache.delete(grid.navigationCache.keys().next().value);grid.navigationCache.set(cacheKey,result);
    return result;
  }
  function distanceToShape(p,shape) {
    return Math.min(...shape.map((a,i)=>{const b=shape[(i+1)%shape.length],dx=b[0]-a[0],dy=b[1]-a[1],t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1)));return Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy);}));
  }
  const nearest=(g,p)=>Math.max(0,Math.min(g.ny-1,Math.floor(p[1]/g.step)))*g.nx+Math.max(0,Math.min(g.nx-1,Math.floor(p[0]/g.step)));
  function shortest(g,free,start,goal,links) {
    const parent=new Int32Array(free.length).fill(-1),queue=[start];parent[start]=start;
    for(let k=0;k<queue.length&&parent[goal]<0;k++){const id=queue[k];for(const n of neighbors(g,id,links))if(free[n]&&parent[n]<0){parent[n]=id;queue.push(n);}}
    if(parent[goal]<0)return [];
    const path=[goal];while(path[path.length-1]!==start)path.push(parent[path[path.length-1]]);return path.reverse();
  }
  function parseRequirements(text) {
    const lower=text.toLowerCase(),rules=[],unsupported=[];
    for(const clause of lower.split(/[;\n]+|\.(?=\s|$)/).map(x=>x.trim()).filter(Boolean)) {
      let m=clause.match(/^(bed|sofa|desk|table|wardrobe|chair|bookshelf)\s+(?:in|in the)\s+(bedroom|living room|kitchen|bathroom|hallway|storage|other room)$/);
      if(m){rules.push({type:m[1],roomName:m[2]});continue;}
      m=clause.match(/^(bed|sofa|desk|table|wardrobe|chair|bookshelf)\s+(near window|against wall|centered)$/);
      if(m){rules.push({type:m[1],preference:m[2]});continue;}
      m=clause.match(/^(?:keep )?(0?\.\d+|\d+(?:\.\d+)?)\s*m\s*(?:walkway|clearance)$/);
      if(m&&Number(m[1])>=.3&&Number(m[1])<=2){rules.push({walkwayM:Number(m[1])});continue;}
      unsupported.push(clause);
    }
    return {parser:"Explicit English grammar v1; no LLM/VLM",rules,unsupported};
  }
  function roomReference(room,plan,grid) {
    grid.roomReferences??=new Map();if(grid.roomReferences.has(room.id))return grid.roomReferences.get(room.id);
    const index=plan.rooms.indexOf(room),ids=grid.points.map((_,id)=>id).filter(id=>grid.free[id]&&grid.roomAt[id]===index);
    let point;
    if(ids.length){const mean=ids.reduce((sum,id)=>[sum[0]+grid.points[id][0]/ids.length,sum[1]+grid.points[id][1]/ids.length],[0,0]);point=grid.points[ids.reduce((best,id)=>Math.hypot(...grid.points[id].map((x,k)=>x-mean[k]))<Math.hypot(...grid.points[best].map((x,k)=>x-mean[k]))?id:best,ids[0])];}
    else point=poly(room).reduce((sum,p)=>[sum[0]+p[0]/poly(room).length,sum[1]+p[1]/poly(room).length],[0,0]);
    grid.roomReferences.set(room.id,point);return point;
  }
  function polygonGap(shape,feature) {
    return Math.min(...shape.map(p=>distanceToShape(p,poly(feature))),...poly(feature).map(p=>distanceToShape(p,shape)));
  }
  function candidateInfo(item,room,plan,ppm,grid) {
    grid.candidateInfo??=new WeakMap();if(grid.candidateInfo.has(item))return grid.candidateInfo.get(item);
    const shape=corners(item,ppm),box=bounds(shape),reference=roomReference(room,plan,grid),terminals=prepareNavigation(plan,grid);
    const boundaries=(plan.walls||[]).length?plan.walls:[room,...(room.holes||[]).map(polygon=>({polygon}))];
    const wallGap=Math.min(...boundaries.map(feature=>polygonGap(shape,feature)))/ppm;
    const windowGap=(plan.windows||[]).length?Math.min(...plan.windows.map(feature=>polygonGap(shape,feature)))/ppm:null;
    const centerDistance=Math.hypot(item.x-reference[0],item.y-reference[1])/ppm;
    let lost=0,flow=0;const blocked=new Set();
    const x0=Math.max(0,Math.floor((box.x0-grid.radius)/grid.step-.5)),x1=Math.min(grid.nx-1,Math.ceil((box.x1+grid.radius)/grid.step-.5));
    const y0=Math.max(0,Math.floor((box.y0-grid.radius)/grid.step-.5)),y1=Math.min(grid.ny-1,Math.ceil((box.y1+grid.radius)/grid.step-.5));
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){const id=y*grid.nx+x;if(grid.free[id]&&overlap(shape,grid.squares[id].shape)){lost++;flow+=terminals.heat[id];blocked.add(id);}}
    let approach=0;for(const group of terminals.groups)for(const port of group.ports)approach=Math.max(approach,port.cells.filter(id=>blocked.has(id)).length/port.cells.length);
    let preference=null;
    if(item.preference==="against wall")preference=1/(1+wallGap);
    if(item.preference==="centered")preference=1/(1+centerDistance);
    if(item.preference==="near window"&&windowGap!==null)preference=1/(1+windowGap);
    const baselineCount=terminals.groups.reduce((sum,group)=>sum+group.cells.length,0);
    const result={wallScore:1/(1+wallGap),centerScore:1/(1+centerDistance),preference,freeLoss:baselineCount?lost/baselineCount:1,flowLoss:terminals.heatTotal?flow/terminals.heatTotal:0,approachLoss:approach};
    grid.candidateInfo.set(item,result);return result;
  }
  function scorePlacement(item,room,plan,ppm,objective,placed,grid) {
    const info=candidateInfo(item,room,plan,ppm,grid),preference=info.preference??.5;
    if(objective==="space")return 2*info.wallScore+2*(1-info.freeLoss)+1.5*(1-info.flowLoss)+1.5*(1-info.approachLoss)+preference*.8;
    if(objective==="circulation")return 4*(1-info.flowLoss)+3*(1-info.approachLoss)+(1-info.freeLoss)+info.wallScore*.4+preference*.6;
    const separation=placed.length?Math.min(1,Math.min(...placed.map(other=>Math.hypot(item.x-other.x,item.y-other.y)/ppm))/2):0;
    return 1.2*info.centerScore+2*(1-info.flowLoss)+2*(1-info.approachLoss)+info.wallScore*.6+preference*1.5+separation*.2;
  }
  function random(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
  function shuffle(array,rng) {
    // Fisher-Yates gives a deterministic permutation with a valid ordering.
    for(let index=array.length-1;index>0;index--){const other=Math.floor(rng()*(index+1));[array[index],array[other]]=[array[other],array[index]];}return array;
  }
  function matchingCost(cost) {
    // Minimum assignment keeps identical chair/copy ID swaps from inventing
    // spatially different alternatives. At most24 items: cubic bounded work.
    const n=cost.length,u=new Float64Array(n+1),v=new Float64Array(n+1),p=new Int32Array(n+1),way=new Int32Array(n+1);
    for(let i=1;i<=n;i++) {
      p[0]=i;let column=0;const min=new Float64Array(n+1).fill(Infinity),used=new Uint8Array(n+1);
      do {used[column]=1;const row=p[column];let delta=Infinity,next=0;
        for(let j=1;j<=n;j++)if(!used[j]){const value=cost[row-1][j-1]-u[row]-v[j];if(value<min[j]){min[j]=value;way[j]=column;}if(min[j]<delta){delta=min[j];next=j;}}
        for(let j=0;j<=n;j++)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else min[j]-=delta;column=next;
      } while(p[column]!==0);
      do {const next=way[column];p[column]=p[next];column=next;}while(column!==0);
    }
    return -v[0];
  }
  function different(a,b,ppm) {
    const key=item=>[item.type,item.widthM,item.depthM,item.roomId,JSON.stringify(item.usage||null)].join(":"),group=items=>{
      const result=new Map();for(const item of items.filter(item=>item.locked!==true)){const label=key(item);if(!result.has(label))result.set(label,[]);result.get(label).push(item);}return result;
    };
    const first=group(a.items),second=group(b.items);let count=0,total=0;
    if([...first.keys()].some(k=>first.get(k).length!==(second.get(k)||[]).length)||[...second.keys()].some(k=>!first.has(k)))return true;
    for(const [label,items] of first) {
      count+=items.length;
      total+=matchingCost(items.map(item=>second.get(label).map(other=>{
        const period=item.usage?.enabled?360:Math.abs(item.widthM-item.depthM)<EPS?90:180,delta=Math.abs(((item.rotation??0)-(other.rotation??0))%period);
        return Math.hypot(item.x-other.x,item.y-other.y)/ppm+(Math.min(delta,period-delta)>EPS?.3:0);
      })));
    }
    return count>0&&total/count>=.3;
  }
  function layoutComponents(placed,requested,plan,ppm,grid,nav) {
    const byRoom=new Map(),preferences=[];
    for(const item of placed) {
      const room=plan.rooms.find(room=>room.id===item.roomId);if(!room)continue;
      if(!byRoom.has(room.id))byRoom.set(room.id,[]);byRoom.get(room.id).push(item);
      if(item.preference){const score=candidateInfo(item,room,plan,ppm,grid).preference;if(score!==null)preferences.push(score);}
    }
    let weightedError=0,count=0;
    for(const [roomId,items] of byRoom){const room=plan.rooms.find(room=>room.id===roomId),center=roomReference(room,plan,grid),average=items.reduce((sum,item)=>[sum[0]+item.x/items.length,sum[1]+item.y/items.length],[0,0]);weightedError+=Math.hypot(average[0]-center[0],average[1]-center[1])/ppm*items.length;count+=items.length;}
    return {placement:placed.length/(requested||1),circulation:nav.quality,balance:count?1/(1+weightedError/count):0,preference:preferences.length?preferences.reduce((a,b)=>a+b,0)/preferences.length:null,occupiedAreaM2:placed.reduce((sum,item)=>sum+item.widthM*item.depthM,0)};
  }
  function optimize(plan,input,ppm,options={}) {
    if(!plan.rooms?.length||!Number.isFinite(ppm)||ppm<=0)throw Error("Define rooms and a measured scale first.");
    if(input.length>24)throw Error("The bounded browser search supports up to 24 furniture items.");
    const parsed=parseRequirements(options.requirements||""),walkwayM=parsed.rules.find(r=>r.walkwayM)?.walkwayM||options.walkwayM||.5,grid=makeGrid(plan,ppm,walkwayM),base=[];
    if(grid.operation.errors.length)throw Error(grid.operation.errors.join(" "));
    // A coarse graph proposes positions. Every complete candidate must also
    // pass the finer graph before it can enter the recommendation/diversity
    // pool. Reuse this exact static graph; only furniture occupancy changes.
    let finalGrid=null;
    const certification={targetGridStepM:.10,checkedLayouts:0,rejectedLayouts:[],scope:"Every returned layout passes both proposal and final full-width access graphs; any-side access proxy."};
    const accessGrid=()=>{
      if(!finalGrid){finalGrid=makeGrid(plan,ppm,walkwayM,.10);finalGrid.stats=grid.stats;grid.stats.gridBuilds++;}
      return finalGrid;
    };
    const items=input.map(i=>{
      const roomRule=parsed.rules.find(r=>r.type===i.type&&r.roomName),pref=parsed.rules.find(r=>r.type===i.type&&r.preference);
      const item={...i};
      if(roomRule)item.roomId=plan.rooms.find(r=>(r.name||"").toLowerCase()===roomRule.roomName)?.id||"__unavailable__";
      if(pref)item.preference=pref.preference;
      // "Any detected room" is an input choice, not missing output metadata.
      // Attach the exact containing room to fixed items without moving them.
      if(item.locked===true&&!item.roomId&&[item.x,item.y,item.widthM,item.depthM,item.rotation??0].every(Number.isFinite)&&item.widthM>0&&item.depthM>0) {
        const shape=corners(item,ppm),room=plan.rooms.find(r=>contained(shape,r));
        if(room)item.roomId=room.id;
      }
      return item;
    });
    const locked=items.filter(i=>i.locked===true),movable=items.filter(i=>i.locked!==true);
    if(locked.length) {
      // Validate the fixed baseline before searching. Adding obstacles cannot
      // repair invalid fixed geometry or restore circulation it already blocks.
      let checked=validate(plan,locked,ppm,{walkwayM,grid});
      if(checked.valid)checked=validate(plan,locked,ppm,{walkwayM,grid:accessGrid()});
      if(!checked.valid) {
        const lockedErrors=checked.errors.map(reason=>`Locked furniture: ${reason}`);
        return {algorithm:"Seeded multi-start search with hard polygon constraints and door-aware route-quality selection",alternatives:[],parsed,walkwayM,attempts:0,lockedCount:locked.length,blockedByLockedItems:true,lockedErrors,work:{...grid.stats},
          explanation:`Locked furniture prevents optimization. ${lockedErrors.join(" ")} Correct its position or unlock it before generating arrangements.`,
          unplaced:items.map(i=>({id:i.id,label:i.label,reason:`Cannot generate a feasible arrangement until the locked furniture is corrected. ${lockedErrors.join(" ")}`}))};
      }
    }
    const requestedRestarts=options.restarts??24,seed=options.seed??2039,maxTrials=options.maxCandidateTrials??20,qualityCandidates=options.qualityCandidates??4;
    if(!Number.isInteger(requestedRestarts)||requestedRestarts<1||requestedRestarts>96)throw Error("Use 1–96 bounded restarts.");
    if(!Number.isInteger(maxTrials)||maxTrials<1||maxTrials>20||!Number.isInteger(qualityCandidates)||qualityCandidates<1||qualityCandidates>maxTrials)throw Error("Use 1–20 candidate trials and a feasible-candidate limit within that budget.");
    const attempts=locked.length&&!movable.length?1:requestedRestarts;
    prepareNavigation(plan,grid);
    const candidateMode=options.candidateMode||"architectural",planGraph=architecture.analyze(plan,grid,ppm);
    if(!["architectural","grid"].includes(candidateMode))throw Error("Use architectural or grid candidate mode.");
    const candidateLists=new Map();
    for(const item of movable) {
      const candidates=[];
      for(const room of plan.rooms.filter(r=>!item.roomId||r.id===item.roomId)) {
        if(candidateMode==="architectural")for(const candidate of architecture.proposals(item,room,plan,ppm)){
          grid.stats.candidateProbes++;
          if(validate(plan,[candidate],ppm,{navigation:false,grid}).valid){candidates.push(candidate);grid.stats.viableCandidates++;}
        }
        const b=bounds(poly(room)),step=Math.max(ppm*.28,(b.x1-b.x0)/24,(b.y1-b.y0)/24),rotations=item.allowRotation===false?[item.rotation||0]:item.usage?.enabled?[0,90,180,270]:[0,90];
        for(const rotation of rotations)for(let y=b.y0+step/2;y<b.y1;y+=step)for(let x=b.x0+step/2;x<b.x1;x+=step) {
          const c={...item,x,y,rotation,roomId:room.id,placementBasis:"Uniform grid fallback"};grid.stats.candidateProbes++;
          if(validate(plan,[c],ppm,{navigation:false,grid}).valid){candidates.push(c);grid.stats.viableCandidates++;}
        }
      }
      candidateLists.set(item.id,candidates);
    }
    for(let run=0;run<attempts;run++) {
      const objective=["space","circulation","balance"][run%3],rng=random(seed+run*97),placed=locked.map(i=>({...i})),unplaced=[];
      const order=[...movable].sort((a,b)=>b.widthM*b.depthM-a.widthM*a.depthM);
      if(run>2)shuffle(order,rng);
      for(const item of order) {
        const candidates=candidateLists.get(item.id).filter(c=>!placed.some(o=>overlap(corners(c,ppm),corners(o,ppm))||!usage.compatible(c,o,ppm))).map(c=>({c,value:scorePlacement(c,plan.rooms.find(r=>r.id===c.roomId),plan,ppm,objective,placed,grid)+(candidateMode==="architectural"?.6*architecture.suitability(item,plan.rooms.find(r=>r.id===c.roomId)):0)+rng()*(run<3?.015:.25)})).sort((a,b)=>b.value-a.value);
        let chosen=null,bestValue=-Infinity,feasible=0;
        for(const {c} of candidates.slice(0,maxTrials)) {
          grid.stats.candidateTrials++;
          const navigation=navigate(plan,[...placed,c],ppm,walkwayM,grid);
          if(navigation.errors.length)continue;
          const info=candidateInfo(c,plan.rooms.find(room=>room.id===c.roomId),plan,ppm,grid);
          const value=navigation.quality*(objective==="circulation"?4:2)+(info.preference??.5)*(objective==="balance"?1.5:1)+info.wallScore*(objective==="space"?.8:.1);
          if(value>bestValue){bestValue=value;chosen=c;}if(++feasible>=qualityCandidates)break;
        }
        if(chosen)placed.push(chosen);else unplaced.push({id:item.id,label:item.label,reason:candidates.length?"No tested position preserves walking clearance and access.":"No collision-free sampled position fits the requested room, size and rotation."});
      }
      const proposalValidation=validate(plan,placed,ppm,{walkwayM,grid});
      if(!proposalValidation.valid)continue;
      certification.checkedLayouts++;
      const validation=validate(plan,placed,ppm,{walkwayM,grid:accessGrid()}),nav=validation.navigation;
      if(!validation.valid){certification.rejectedLayouts.push({seed:seed+run*97,placed:placed.length,errors:validation.errors});continue;}
      const resultComponents=layoutComponents(placed,items.length,plan,ppm,grid,nav);
      const weights=objective==="space"?{placement:.55,circulation:.25,preference:.15,balance:.05}:objective==="circulation"?{placement:.40,circulation:.45,preference:.10,balance:.05}:{placement:.40,circulation:.25,preference:.15,balance:.20};
      const available=Object.entries(weights).filter(([key])=>resultComponents[key]!==null),weight=available.reduce((sum,[,value])=>sum+value,0);
      base.push({objective,items:placed,unplaced,score:100*available.reduce((sum,[key,value])=>sum+resultComponents[key]*value,0)/weight,components:resultComponents,navigation:nav,validation,seed:seed+run*97});
    }
    base.sort((a,b)=>b.items.length-a.items.length||b.score-a.score);
    const alternatives=[],maxPlaced=base[0]?.items.length||0,pool=base.filter(candidate=>candidate.items.length===maxPlaced);
    for(const objective of ["space","circulation","balance"]) {
      const found=pool.find(a=>a.objective===objective&&a.items.length&&alternatives.every(b=>different(a,b,ppm)));
      if(found)alternatives.push(found);
    }
    for(const a of pool)if(alternatives.length<3&&a.items.length&&alternatives.every(b=>different(a,b,ppm)))alternatives.push(a);
    return {algorithm:"Floorplan-aware room-Door graph and architectural-anchor search with reviewed operation spaces and final access checks",candidateMode,planGraph,alternatives,parsed,walkwayM,attempts,work:{...grid.stats},certification,searchBudget:{restarts:attempts,maxCandidateTrials:maxTrials,feasibleCandidateLimit:qualityCandidates},lockedCount:locked.length,explanation:locked.length&&!movable.length?"All requested furniture is locked. One unchanged feasible layout is available; unlock an item to generate different placements.":alternatives.length<3?"The bounded search found fewer than three distinct layouts passing the final access check. Try fewer/smaller items or review model geometry. This is not a proof of mathematical infeasibility.":"Returned layouts pass both full-width access graphs and differ by at least 0.30 m minimum-matched displacement/rotation penalty among movable furniture; identical copy swaps do not count. Scores combine request completion, measured grid circulation, available preferences and room-relative balance; they are explicit heuristics, not learned quality.",unplaced:alternatives[0]?.unplaced||items.map(i=>({id:i.id,label:i.label,reason:"No final-access-certified layout found within the search budget."}))};
  }
  return {inside,inFeature,intersects,overlap,hits,corners,contained,validate,makeGrid,navigate,parseRequirements,optimize,different};
});
