"use strict";
/* Known synthetic geometry tests navigation quality, not learned layout quality.
 * Physical dimensions are exact only for these fabricated fixtures. No CNN runs.
 */
const assert = require("node:assert/strict");
const O = require("../dist/optimizer.js");
const rect = (x,y,w,h) => ({polygon:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]});
const ppm = 100, walkway = .5, EPS = 1e-7;
const cases = [], failures=[];
function check(name,run) {
  try {run();cases.push(name);}
  catch(error) {failures.push(new Error(name,{cause:error}));}
}
const roomPlan = doors => ({imageSize:{width:1000,height:600},
  rooms:[{...rect(10,10,980,580),id:"main",name:"Living room"}],
  doors,walls:[],fixtures:[],windows:[]});
const opposing = roomPlan([rect(10,250,25,100),rect(965,250,25,100)]);
const longItem = {id:"divider",label:"Freestanding divider",type:"bookshelf",
  widthM:.4,depthM:4,roomId:"main",x:500,y:300,rotation:0};

function boxOf(item) {
  // These oracle fixtures use only 0/90deg; this code does not call O.corners.
  assert.equal((item.rotation || 0)%90,0);
  const swap=Math.abs((item.rotation || 0)%180)===90;
  const w=(swap?item.depthM:item.widthM)*ppm;
  const h=(swap?item.widthM:item.depthM)*ppm;
  return {x0:item.x-w/2,x1:item.x+w/2,y0:item.y-h/2,y1:item.y+h/2};
}
function lengthM(points) {
  return points.slice(1).reduce((sum,p,i)=>sum+Math.hypot(p[0]-points[i][0],p[1]-points[i][1])/ppm,0);
}
function assertPhysicalRoutes(nav,items) {
  const radius=walkway*ppm/2;
  const obstacles=items.map(boxOf);
  assert(Array.isArray(nav.routeDetails));
  for(const detail of nav.routeDetails) {
    assert(["door","room","furniture"].includes(detail.kind));
    assert.notEqual(detail.targetId,undefined);
    assert.equal(typeof detail.label,"string");
    const points=detail.points;
    assert(Array.isArray(points)&&points.length>0,"An exported route needs actual physical points");
    assert(points.every(p=>p.length===2&&p.every(Number.isFinite)));
    assert(Math.abs(detail.distanceM-lengthM(points))<EPS,"Distance must equal the exported route length");
    for(let i=0;i<points.length;i++) {
      const p=points[i],q=points[Math.min(i+1,points.length-1)];
      assert(Math.abs(p[0]-q[0])<EPS||Math.abs(p[1]-q[1])<EPS,"Grid routes must use swept checked cardinal edges");
      const swept={x0:Math.min(p[0],q[0])-radius,x1:Math.max(p[0],q[0])+radius,
        y0:Math.min(p[1],q[1])-radius,y1:Math.max(p[1],q[1])+radius};
      assert(swept.x0>=10-EPS&&swept.y0>=10-EPS&&swept.x1<=990+EPS&&swept.y1<=590+EPS,
        "The complete continuous walking footprint must stay inside the room");
      for(const b of obstacles) {
        const overlapX=Math.min(swept.x1,b.x1)-Math.max(swept.x0,b.x0);
        const overlapY=Math.min(swept.y1,b.y1)-Math.max(swept.y0,b.y0);
        assert(overlapX<=EPS||overlapY<=EPS,"A swept walking footprint must not cut through furniture");
      }
    }
  }
  assert(nav.routeDetails.some(d=>d.kind==="door"&&d.distanceM>5),
    "Separated opposing doors need a genuine nonzero route, not a synthetic zero");
}

check("A connected layout with a long door detour scores below the same edge-aligned item",()=>{
  const central=O.navigate(opposing,[longItem],ppm,walkway);
  const edgeItem={...longItem,x:500,y:540,rotation:90};
  const edge=O.navigate(opposing,[edgeItem],ppm,walkway);
  assert.deepEqual(central.errors,[]);assert.deepEqual(edge.errors,[]);
  assert.equal(central.connectivity,1);assert.equal(edge.connectivity,1);
  assert(Number.isFinite(central.doorRouteEfficiency)&&Number.isFinite(edge.doorRouteEfficiency));
  assert(central.doorRouteEfficiency<edge.doorRouteEfficiency,
    "Fixed-door distance must distinguish detours even when every cell remains connected");
  assert(central.quality<edge.quality,"Circulation quality must reflect the real route cost");
  assertPhysicalRoutes(central,[longItem]);assertPhysicalRoutes(edge,[edgeItem]);
});

check("Removing floor in a smaller disconnected component cannot improve retained area or quality",()=>{
  const plan={imageSize:{width:1000,height:600},
    rooms:[{...rect(10,10,700,580),id:"large"},{...rect(760,10,230,580),id:"small"}],
    doors:[],walls:[],fixtures:[],windows:[]};
  const grid=O.makeGrid(plan,ppm,walkway),empty=O.navigate(plan,[],ppm,walkway,grid);
  const blocked=O.navigate(plan,[{id:"small-item",widthM:1,depthM:1,x:875,y:300,rotation:0,roomId:"small"}],ppm,walkway,grid);
  assert.deepEqual(blocked.errors,[]);
  assert(blocked.connectivity>empty.connectivity,"Fixture must expose the old largest/surviving denominator trap");
  assert.equal(empty.walkableRetention,1);
  assert(blocked.walkableRetention<empty.walkableRetention);
  assert(blocked.quality<=empty.quality+EPS,"Losing walkable cells must not become a quality gain");
});

check("Both baseline-reachable sides of a doorway must retain a usable approach",()=>{
  const plan={imageSize:{width:1000,height:600},
    rooms:[{...rect(10,10,440,580),id:"left"},{...rect(490,10,500,580),id:"right"}],
    doors:[rect(430,250,80,100)],walls:[rect(450,10,40,240),rect(450,350,40,240)],fixtures:[],windows:[]};
  assert.deepEqual(O.navigate(plan,[],ppm,walkway).errors,[]);
  const blocker={id:"right-approach-blocker",widthM:.4,depthM:1.4,x:550,y:300,rotation:0,roomId:"right"};
  assert(O.validate(plan,[blocker],ppm,{navigation:false}).valid,"Furniture clears the door mask itself");
  const navigation=O.navigate(plan,[blocker],ppm,walkway);
  assert(navigation.errors.length,"A clear left side cannot hide the blocked right-side approach");
  assert(!O.validate(plan,[blocker],ppm,{walkwayM:walkway}).valid);
});

check("An item with no room access graph is rejected despite another traversable room",()=>{
  const plan={imageSize:{width:800,height:600},
    rooms:[{...rect(10,10,590,580),id:"large"},{...rect(650,10,70,70),id:"tiny"}],
    doors:[],walls:[],fixtures:[],windows:[]};
  const item={id:"isolated-chair",widthM:.4,depthM:.4,x:685,y:45,rotation:0,roomId:"tiny"};
  assert(O.validate(plan,[item],ppm,{navigation:false}).valid);
  assert(O.navigate(plan,[item],ppm,walkway).errors.length,
    "A large room elsewhere must not hide a furniture item without any usable perimeter access");
  assert(!O.validate(plan,[item],ppm,{walkwayM:walkway}).valid);
});

check("Unavailable door metrics are null and grid-work counters record real cache behavior",()=>{
  const plan=roomPlan([]),grid=O.makeGrid(plan,ppm,walkway);
  const item={id:"desk",widthM:1.2,depthM:.6,x:700,y:300,rotation:0,roomId:"main"};
  const nav=O.navigate(plan,[item],ppm,walkway,grid);
  assert.deepEqual(nav.errors,[]);
  assert.equal(nav.doorRouteEfficiency,null);assert.equal(nav.doorApproachCoverage,null);
  assert.equal(nav.unavailableDoorCount,0);
  assert(Number.isFinite(nav.quality)&&nav.quality>=0&&nav.quality<=1);
  assert(Number.isFinite(nav.walkableRetention)&&nav.walkableRetention>0&&nav.walkableRetention<1);
  assert(nav.meanAccessDistanceM===null||Number.isFinite(nav.meanAccessDistanceM));
  const names=["gridBuilds","candidateProbes","viableCandidates","candidateTrials","validateCalls",
    "navigationCalls","navigationCacheHits","bfsExpansions"];
  assert(names.every(name=>Number.isInteger(grid.stats[name])&&grid.stats[name]>=0));
  assert.equal(grid.stats.gridBuilds,1);
  const before={...grid.stats};
  assert.deepEqual(O.navigate(plan,[item],ppm,walkway,grid),nav);
  assert.equal(grid.stats.navigationCalls,before.navigationCalls+1);
  assert.equal(grid.stats.navigationCacheHits,before.navigationCacheHits+1);
  assert.equal(grid.stats.bfsExpansions,before.bfsExpansions,"A cache hit must not claim another BFS");
});

check("Seed zero is honored, repeatable and preserves exact locked poses and meaningful alternatives",()=>{
  const plan=roomPlan([rect(10,250,25,100)]);
  const locked=Object.freeze({id:"fixed",type:"desk",widthM:1,depthM:.6,x:780.25,y:430.75,
    rotation:37.5,roomId:"main",locked:true,preference:"against wall"});
  const requests=Object.freeze([locked,Object.freeze({id:"sofa",type:"sofa",widthM:2,depthM:.9,roomId:"main"})]);
  const original=JSON.stringify(requests),options={seed:0,restarts:6,walkwayM:walkway};
  const first=O.optimize(plan,requests,ppm,options),again=O.optimize(plan,requests,ppm,options);
  assert.equal(first.alternatives.length,3);
  assert.deepEqual(first.alternatives,again.alternatives);
  assert.equal(JSON.stringify(requests),original);
  for(const alternative of first.alternatives) {
    assert.equal(alternative.seed%97,0,"Seed zero must not fall back to seed2039");
    assert.deepEqual(alternative.items.find(i=>i.id==="fixed"),locked);
    assert(O.validate(plan,alternative.items,ppm,{walkwayM:walkway}).valid);
  }
  for(let i=0;i<first.alternatives.length;i++)for(let j=0;j<i;j++)
    assert(O.different(first.alternatives[i],first.alternatives[j],ppm));
});

console.log(JSON.stringify({suite:"navigation-quality",passed:cases.length,failed:failures.length,cases,
  scope:"Independent known synthetic geometry; no neural inference, real-floor scale or learned-quality claim."},null,2));
if(failures.length)throw new AggregateError(failures,"Navigation quality regressions failed");
