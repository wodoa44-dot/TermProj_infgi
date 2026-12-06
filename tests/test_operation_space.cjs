"use strict";
/* Synthetic measured geometry: operation-space behavior, not ergonomic norms. */
const assert=require("node:assert/strict"),O=require("../dist/optimizer.js"),U=require("../dist/usage-geometry.js"),old=require("../dist/optimizer-before-operation.js");
const rect=(x,y,w,h)=>({polygon:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]});
const plan=()=>({imageSize:{width:700,height:600},rooms:[{...rect(20,20,660,560),id:"living",name:"Living room"}],walls:[],fixtures:[],windows:[],doors:[{...rect(20,120,10,100),id:"entry",swing:{reviewed:true,hinge:[20,120],closedTip:[20,220],sweepDeg:-90,marginM:.05,thicknessM:.04}}]});
const desk={id:"desk",label:"Desk",type:"desk",x:360,y:300,widthM:1.2,depthM:.6,roomId:"living",rotation:0,allowRotation:true,usage:{enabled:true,frontSide:"bottom",widthM:1.2,depthM:.8}};
let passed=0;
function test(label,run){try{run();passed++;console.log("PASS: "+label);}catch(error){error.message=label+": "+error.message;throw error;}}
test("previously clear footprint inside a swing is now rejected",()=>{
  const p=plan(),chair={id:"chair",type:"chair",roomId:"living",x:80,y:180,widthM:.3,depthM:.3,rotation:0};
  assert(old.validate(p,[chair],100,{navigation:false}).valid);
  assert(!O.validate(p,[chair],100,{navigation:false}).valid);
});
test("front zones rotate with furniture and a back-side route cannot replace them",()=>{
  const p=plan(),blocker={id:"block",type:"chair",roomId:"living",x:360,y:380,widthM:.4,depthM:.4,rotation:0};
  assert(old.validate(p,[desk,blocker],100,{navigation:false}).valid);
  assert(!O.validate(p,[desk,blocker],100,{navigation:false}).valid);
  assert(O.validate(p,[{...desk,rotation:180},blocker],100).valid);
  const a=U.frontZone(desk,100),b=U.frontZone({...desk,rotation:180},100);
  assert(a.polygon.every(point=>point[1]>=330));assert(b.polygon.every(point=>point[1]<=270+1e-7));
});
test("all signed sweep intervals are conservatively enclosed including arc midpoints",()=>{
  for(const sweep of [-180,-90,37,90,180]){
    const door={...plan().doors[0],swing:{...plan().doors[0].swing,sweepDeg:sweep}},g=U.doorGeometry(door,100);
    for(let k=0;k<=1000;k++){const angle=Math.PI/2+sweep*Math.PI/180*k/1000,point=[20+100*Math.cos(angle),120+100*Math.sin(angle)];assert(O.inFeature(point,g.core));}
  }
});
test("open leaf blocks walking but the temporary swing is not a solid walking obstacle",()=>{
  const p=plan(),grid=O.makeGrid(p,100,.5,.1),leaf=U.doorGeometry(p.doors[0],100).leaf;
  assert(grid.operation.doors.length===1);assert(grid.squares.some((square,id)=>grid.free[id]&&U.positiveOverlap(square.shape,U.doorGeometry(p.doors[0],100).core.polygon)));
  assert(grid.squares.every((square,id)=>!grid.free[id]||!O.hits(square.shape,leaf)));
});
test("invalid reviewed dimensions stop search; unreviewed doors remain explicit",()=>{
  const p=plan();p.doors[0].swing.sweepDeg=Infinity;assert.throws(()=>O.optimize(p,[desk],100),/invalid reviewed/);
  delete p.doors[0].swing;const checked=O.validate(p,[desk],100);assert(checked.valid);assert.equal(checked.operation.unreviewedDoors,1);
});
test("architectural proposals preserve hard constraints, locks and front access",()=>{
  const p=plan(),fixed={...desk,id:"fixed",x:500,y:150,rotation:0,locked:true},requests=[fixed,{...desk,id:"second",x:0,y:0}],result=O.optimize(p,requests,100,{seed:2039,restarts:12});
  assert(result.alternatives.length>=1);assert(result.planGraph.connections.length>0);
  for(const a of result.alternatives){assert.equal(a.items.length,2);assert.deepEqual(a.items.find(i=>i.id==="fixed"),fixed);assert(O.validate(p,a.items,100).valid);assert(a.navigation.routeDetails.some(r=>r.label.includes("front-use")));}
  assert(result.alternatives.some(a=>a.items.some(i=>i.placementBasis?.includes("boundary"))));
});
console.log(JSON.stringify({suite:"operation-space",passed}));
