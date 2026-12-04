/* Deterministic, bounded furniture search. Polygon clipping is bundled locally. */
(function (root, factory) {
  const clipping = typeof module === "object" && module.exports ? require("./vendor/polygon-clipping.umd.min.js") : root.polygonClipping;
  const api = factory(clipping);
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.LayoutOptimizer = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function (clipping) {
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
    if(!errors.length&&options.navigation!==false) {
      const nav=navigate(plan,items,ppm,options.walkwayM||.5,options.grid);
      errors.push(...nav.errors);
      return {valid:!errors.length,errors,navigation:nav};
    }
    return {valid:!errors.length,errors};
  }
  function bounds(points) {
    return {x0:Math.min(...points.map(p=>p[0])),y0:Math.min(...points.map(p=>p[1])),x1:Math.max(...points.map(p=>p[0])),y1:Math.max(...points.map(p=>p[1]))};
  }
  const rectangle=(x0,y0,x1,y1)=>[[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
  const boxesOverlap=(a,b)=>a.x0<=b.x1&&a.x1>=b.x0&&a.y0<=b.y1&&a.y1>=b.y0;
  function walkingRegions(plan) {
    if(!clipping)throw Error("The bundled polygon-clipping runtime did not load. Reload the complete application.");
    const rings=f=>[poly(f),...(f.holes||[])].map(r=>r.map(p=>[p[0],p[1]]));
    const regions=[...(plan.rooms||[]),...(plan.doors||[])].filter(f=>poly(f).length>=3).map(rings);
    const blocked=[...(plan.walls||[]),...(plan.fixtures||[])].filter(f=>poly(f).length>=3).map(rings);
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
  function makeGrid(plan,ppm,walkwayM) {
    const {width,height}=plan.imageSize,step=Math.max(ppm*.16,width/90,height/90),nx=Math.ceil(width/step),ny=Math.ceil(height/step);
    const radius=walkwayM*ppm/2,roomAt=new Int16Array(nx*ny).fill(-1),free=new Uint8Array(nx*ny),links=new Uint8Array(nx*ny),points=[],squares=[],edges=[];
    const regions=walkingRegions(plan);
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
    return {nx,ny,step,radius,points,free,roomAt,links,squares,edges};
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
        const id=queue[at];
        for(const n of neighbors(grid,id,links))if(free[n]&&labels[n]<0) {labels[n]=label;queue.push(n);}
      }
      groups.push(queue);
    }
    return {labels,groups};
  }
  function navigate(plan,items,ppm,walkwayM=.5,givenGrid) {
    const grid=givenGrid||makeGrid(plan,ppm,walkwayM),free=grid.free.slice(),links=grid.links.slice(),errors=[];
    const cacheKey=items.map(i=>[i.id,i.x,i.y,i.widthM,i.depthM,i.rotation||0].join(":")).sort().join("|");
    if(grid.navigationCache?.has(cacheKey))return grid.navigationCache.get(cacheKey);
    const furniture=items.map(item=>{const shape=corners(item,ppm);return {shape,bounds:bounds(shape)};});
    for(const item of furniture) {
      grid.squares.forEach((square,k)=>{if(free[k]&&boxesOverlap(square.bounds,item.bounds)&&overlap(square.shape,item.shape))free[k]=0;});
    }
    for(const edge of grid.edges)if(free[edge.from]&&free[edge.to]&&furniture.some(item=>boxesOverlap(edge.bounds,item.bounds)&&overlap(edge.shape,item.shape))) {
      links[edge.from]&=~edge.forward;links[edge.to]&=~edge.reverse;
    }
    const baseline=grid.baseline||(grid.baseline=components(grid,grid.free)),current=components(grid,free,links),routes=[];
    if(!grid.baselineTargets)grid.baselineTargets=baseline.groups.map(group=>{
      const roomIds=[...new Set(group.map(k=>grid.roomAt[k]).filter(k=>k>=0))];
      const targets=roomIds.map(r=>group.filter(k=>grid.roomAt[k]===r));
      (plan.doors||[]).forEach(door=>{const near=group.filter(k=>distanceToShape(grid.points[k],poly(door))<=grid.radius+grid.step*1.5);if(near.length)targets.push(near);});
      return targets;
    });
    // Preserve a common component for each originally reachable room/door and furniture access.
    baseline.groups.forEach((group,groupId)=>{
      if(group.length<3)return;
      const targets=grid.baselineTargets[groupId].map(target=>target.filter(k=>free[k]));
      items.forEach(item=>{
        const box=corners(item,ppm),p=[item.x,item.y];
        const originalNear=group.filter(k=>Math.hypot(grid.points[k][0]-p[0],grid.points[k][1]-p[1])<Math.max(item.widthM,item.depthM)*ppm+grid.step);
        if(!originalNear.length)return;
        const access=group.filter(k=>free[k]&&distanceToShape(grid.points[k],box)<=grid.radius+grid.step*1.8);
        if(access.length)targets.push(access);else if(groupId===baseline.labels[nearest(grid,p)])targets.push([]);
      });
      if(targets.some(t=>!t.length)) {errors.push("A room, door or furniture access point has no walking clearance.");return;}
      if(!targets.length)return;
      let common=new Set(targets[0].map(k=>current.labels[k]));
      targets.slice(1).forEach(t=>{const next=new Set(t.map(k=>current.labels[k]));common=new Set([...common].filter(x=>next.has(x)));});
      if(!common.size){errors.push("Furniture disconnects previously reachable rooms, doors or access points.");return;}
      const label=[...common].sort((a,b)=>current.groups[b].length-current.groups[a].length)[0];
      const start=targets[0].find(k=>current.labels[k]===label);
      targets.slice(1).forEach(t=>{const goal=t.find(k=>current.labels[k]===label);routes.push(shortest(grid,free,start,goal,links).map(k=>grid.points[k]));});
    });
    if(!baseline.groups.some(g=>g.length>=3))errors.push("No traversable grid exists at this scale and walking width.");
    const total=free.reduce((a,b)=>a+b,0),largest=Math.max(0,...current.groups.map(g=>g.length));
    const result={errors:[...new Set(errors)],routes,walkwayM,gridStepM:grid.step/ppm,freeAreaM2:total*grid.step**2/ppm**2,connectivity:total?largest/total:0,baselineComponents:baseline.groups.filter(g=>g.length>=3).length,clearanceMethod:"Complete walking-square and swept-edge polygon containment; furniture intersections checked on cells and edges. Finite grid may miss feasible continuous paths."};
    grid.navigationCache??=new Map();
    if(grid.navigationCache.size>=128)grid.navigationCache.delete(grid.navigationCache.keys().next().value);
    grid.navigationCache.set(cacheKey,result);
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
  function scorePlacement(item,room,plan,ppm,objective,placed) {
    const b=bounds(poly(room)),d=Math.min(item.x-b.x0,b.x1-item.x,item.y-b.y0,b.y1-item.y)/ppm,center=Math.hypot(item.x-(b.x0+b.x1)/2,item.y-(b.y0+b.y1)/2)/ppm;
    let score=objective==="space"?-d:objective==="circulation"?center:-Math.abs(center-1.2);
    if(item.preference==="against wall")score-=d*2;
    if(item.preference==="centered")score-=center*2;
    if(item.preference==="near window"&&(plan.windows||[]).length)score-=Math.min(...plan.windows.map(w=>distanceToShape([item.x,item.y],poly(w))))/ppm*2;
    if(objective==="balance"&&placed.length)score+=Math.min(...placed.map(o=>Math.hypot(item.x-o.x,item.y-o.y)))/ppm*.2;
    return score;
  }
  function random(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
  function different(a,b,ppm) {
    // Fixed furniture cannot contribute displacement or dilute differences
    // between the remaining movable requests.
    const common=a.items.filter(i=>i.locked!==true&&b.items.some(j=>j.id===i.id&&j.locked!==true));
    if(!common.length)return false;
    return common.reduce((s,i)=>{const j=b.items.find(j=>j.id===i.id);return s+Math.hypot(i.x-j.x,i.y-j.y)/ppm+((i.rotation-j.rotation)%180?.3:0);},0)/common.length>=.3;
  }
  function optimize(plan,input,ppm,options={}) {
    if(!plan.rooms?.length||!Number.isFinite(ppm)||ppm<=0)throw Error("Define rooms and a measured scale first.");
    if(input.length>24)throw Error("The bounded browser search supports up to 24 furniture items.");
    const parsed=parseRequirements(options.requirements||""),walkwayM=parsed.rules.find(r=>r.walkwayM)?.walkwayM||options.walkwayM||.5,grid=makeGrid(plan,ppm,walkwayM),base=[];
    const items=input.map(i=>{
      const roomRule=parsed.rules.find(r=>r.type===i.type&&r.roomName),pref=parsed.rules.find(r=>r.type===i.type&&r.preference);
      const item={...i,roomId:roomRule?(plan.rooms.find(r=>(r.name||"").toLowerCase()===roomRule.roomName)?.id||"__unavailable__"):i.roomId,preference:pref?.preference||i.preference};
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
      const checked=validate(plan,locked,ppm,{walkwayM,grid});
      if(!checked.valid) {
        const lockedErrors=checked.errors.map(reason=>`Locked furniture: ${reason}`);
        return {algorithm:"Seeded multi-start greedy search with hard polygon constraints and grid BFS",alternatives:[],parsed,walkwayM,attempts:0,lockedCount:locked.length,blockedByLockedItems:true,lockedErrors,
          explanation:`Locked furniture prevents optimization. ${lockedErrors.join(" ")} Correct its position or unlock it before generating arrangements.`,
          unplaced:items.map(i=>({id:i.id,label:i.label,reason:`Cannot generate a feasible arrangement until the locked furniture is corrected. ${lockedErrors.join(" ")}`}))};
      }
    }
    const attempts=locked.length&&!movable.length?1:options.restarts||24;
    const candidateLists=new Map();
    for(const item of movable) {
      const candidates=[];
      for(const room of plan.rooms.filter(r=>!item.roomId||r.id===item.roomId)) {
        const b=bounds(poly(room)),step=Math.max(ppm*.28,(b.x1-b.x0)/24,(b.y1-b.y0)/24),rotations=item.allowRotation===false?[item.rotation||0]:[0,90];
        for(const rotation of rotations)for(let y=b.y0+step/2;y<b.y1;y+=step)for(let x=b.x0+step/2;x<b.x1;x+=step) {
          const c={...item,x,y,rotation,roomId:room.id};
          if(validate(plan,[c],ppm,{navigation:false}).valid)candidates.push(c);
        }
      }
      candidateLists.set(item.id,candidates);
    }
    for(let run=0;run<attempts;run++) {
      const objective=["space","circulation","balance"][run%3],rng=random((options.seed||2039)+run*97),placed=locked.map(i=>({...i})),unplaced=[];
      const order=[...movable].sort((a,b)=>b.widthM*b.depthM-a.widthM*a.depthM);
      if(run>2)order.sort(()=>rng()-.5);
      for(const item of order) {
        const candidates=candidateLists.get(item.id).filter(c=>!placed.some(o=>overlap(corners(c,ppm),corners(o,ppm)))).map(c=>({c,value:scorePlacement(c,plan.rooms.find(r=>r.id===c.roomId),plan,ppm,objective,placed)+rng()*(run<3?.03:1)})).sort((a,b)=>b.value-a.value);
        let chosen=null;
        for(const {c} of candidates.slice(0,20))if(!navigate(plan,[...placed,c],ppm,walkwayM,grid).errors.length){chosen=c;break;}
        if(chosen)placed.push(chosen);else unplaced.push({id:item.id,label:item.label,reason:candidates.length?"No tested position preserves walking clearance and access.":"No collision-free sampled position fits the requested room, size and rotation."});
      }
      const validation=validate(plan,placed,ppm,{walkwayM,grid}),nav=validation.navigation;
      if(!validation.valid)continue;
      const area=placed.reduce((a,i)=>a+i.widthM*i.depthM,0),space=placed.length/(items.length||1),circulation=nav.connectivity,balance=placed.length?1/(1+Math.hypot(placed.reduce((a,i)=>a+i.x,0)/placed.length-plan.imageSize.width/2,placed.reduce((a,i)=>a+i.y,0)/placed.length-plan.imageSize.height/2)/ppm):0;
      const weights=objective==="space"?[.7,.2,.1]:objective==="circulation"?[.35,.55,.1]:[.4,.3,.3];
      base.push({objective,items:placed,unplaced,score:100*(space*weights[0]+circulation*weights[1]+balance*weights[2]),components:{placement:space,circulation,balance,occupiedAreaM2:area},navigation:nav,validation,seed:(options.seed||2039)+run*97});
    }
    base.sort((a,b)=>b.items.length-a.items.length||b.score-a.score);
    const alternatives=[];
    for(const objective of ["space","circulation","balance"]) {
      const found=base.find(a=>a.objective===objective&&a.items.length&&alternatives.every(b=>different(a,b,ppm)));
      if(found)alternatives.push(found);
    }
    for(const a of base)if(alternatives.length<3&&a.items.length&&alternatives.every(b=>different(a,b,ppm)))alternatives.push(a);
    return {algorithm:"Seeded multi-start greedy search with hard polygon constraints and grid BFS",alternatives,parsed,walkwayM,attempts,lockedCount:locked.length,explanation:locked.length&&!movable.length?"All requested furniture is locked. One unchanged feasible layout is available; unlock an item to generate different placements.":alternatives.length<3?"The bounded search found fewer than three distinct feasible layouts. Try fewer/smaller items, review model geometry, or reduce walking width. This is not a proof of mathematical infeasibility.":"Three layouts differ by at least 0.30 m mean displacement/rotation penalty among movable furniture. Scores are explicit heuristic preferences, not learned quality.",unplaced:alternatives[0]?.unplaced||items.map(i=>({id:i.id,label:i.label,reason:"No feasible layout found within the search budget."}))};
  }
  return {inside,inFeature,intersects,overlap,hits,corners,contained,validate,makeGrid,navigate,parseRequirements,optimize,different};
});
