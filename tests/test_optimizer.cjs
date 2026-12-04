"use strict";
const assert=require("node:assert/strict");
const O=require("../dist/optimizer.js");
const rect=(x,y,w,h)=>({polygon:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]});
const plan={imageSize:{width:620,height:520},rooms:[{...rect(10,10,600,500),id:"living",name:"Living room"}],doors:[rect(275,10,70,25)],walls:[],fixtures:[rect(10,200,60,80)],windows:[rect(100,10,80,5)]};
const items=[{id:"sofa",label:"Sofa",type:"sofa",widthM:2,depthM:.9},{id:"desk",label:"Desk",type:"desk",widthM:1.2,depthM:.6},{id:"table",label:"Table",type:"table",widthM:1.2,depthM:.75}];
const started=Date.now();
const result=O.optimize(plan,items,100,{seed:2039,restarts:12,requirements:"desk near window; keep 0.5 m walkway"});
assert.equal(result.alternatives.length,3);
for(const a of result.alternatives){assert.equal(a.items.length,3);assert(O.validate(plan,a.items,100,{walkwayM:.5}).valid);assert(a.navigation.routes.length);assert.equal(a.unplaced.length,0);}
assert(O.different(result.alternatives[0],result.alternatives[1],100));
const again=O.optimize(plan,items,100,{seed:2039,restarts:12,requirements:"desk near window; keep 0.5 m walkway"});
assert.deepEqual(result.alternatives.map(a=>a.items),again.alternatives.map(a=>a.items));
const impossible=O.optimize(plan,[{...items[0],widthM:10,depthM:10}],100,{restarts:3});
assert.equal(impossible.alternatives.length,0);assert.equal(impossible.unplaced.length,1);
const bad=[{...items[0],x:40,y:230,rotation:0}];assert(!O.validate(plan,bad,100).valid);
assert(!O.validate(plan,[{...items[0],x:300,y:25,rotation:0}],100).valid);
const concave={polygon:[[0,0],[200,0],[200,200],[120,200],[120,50],[80,50],[80,200],[0,200]]};
assert(!O.contained([[20,100],[180,100],[180,150],[20,150]],concave),"Corners must not bridge a concave exterior notch");
const hole={...rect(0,0,400,400),holes:[rect(150,150,30,30).polygon]};
assert(!O.contained(rect(100,100,160,160).polygon,hole));
const corridor={imageSize:{width:600,height:200},rooms:[{...rect(1,1,598,198),id:"hall"}],doors:[rect(1,50,20,80),rect(579,50,20,80)],walls:[],fixtures:[]};
const blocker={id:"block",label:"Block",widthM:.5,depthM:1.5,x:300,y:100,rotation:0};
assert(!O.validate(corridor,[blocker],100,{walkwayM:.6}).valid,"Do not block a corridor with an inflated walking footprint");
const parser=O.parseRequirements("bed in bedroom; desk near window; keep 0.8 m walkway; make it beautiful");
assert.equal(parser.rules.length,3);assert.deepEqual(parser.unsupported,["make it beautiful"]);
assert.equal(O.parseRequirements("책상은 창가에").unsupported.length,1);
const notchPlan={imageSize:{width:200,height:200},rooms:[{id:"notched",polygon:[[0,0],[90,0],[90,140],[95,140],[95,0],[200,0],[200,200],[0,200]]}],walls:[],doors:[],fixtures:[]};
const notchGrid=O.makeGrid(notchPlan,100,.5),notchIndex=7*notchGrid.nx+6;
assert.deepEqual(notchGrid.points[notchIndex],[104,120]);
assert.equal(notchGrid.free[notchIndex],0,"Walking square must not bridge a thin exterior notch missed by its center and four corners");
const seamed={imageSize:{width:400,height:240},rooms:[{...rect(1,1,199,238),id:"left"},{...rect(200,1,199,238),id:"right"}],walls:[],doors:[],fixtures:[]};
const seamedNav=O.navigate(seamed,[],100,.5);
assert.equal(seamedNav.baselineComponents,1,"Adjacent room polygons must be unioned before clearance testing");
const fine={imageSize:{width:1000,height:100},rooms:[{...rect(0,0,1000,100),id:"tiny-grid"}],fixtures:[rect(12,0,1,100)],walls:[],doors:[]};
const fineGrid=O.makeGrid(fine,1,.5);
assert(fineGrid.free[0]&&fineGrid.free[1],"Clearance endpoints are on opposite sides of the thin fixture");
assert.equal(fineGrid.links[0]&2,0,"Swept-edge test must reject a fixture between safe cell endpoints");
const fineFurniture={...fine,fixtures:[]};
const split=O.navigate(fineFurniture,[{id:"thin",widthM:1,depthM:100,x:12.5,y:50,rotation:0}],1,.5);
assert(split.connectivity<1,"Furniture must block connecting edges even if neither endpoint footprint touches it");

const lockedScenarios=[];
const fixed=Object.freeze({id:"fixed-desk",label:"Fixed desk",type:"desk",widthM:1.2,depthM:.6,x:480.25,y:390.75,rotation:37.5,roomId:"living",preference:"against wall",locked:true,allowRotation:true});
const fixedRequests=Object.freeze([fixed,Object.freeze({...items[0]}),Object.freeze({...items[2]})]);
const originalFixedInput=JSON.stringify(fixedRequests);
const fixedResult=O.optimize(plan,fixedRequests,100,{seed:2039,restarts:12});
assert.equal(fixedResult.alternatives.length,3);
assert.equal(fixedResult.lockedCount,1);
for(const a of fixedResult.alternatives) {
  const kept=a.items.find(i=>i.id===fixed.id);
  assert.deepEqual(kept,fixed,"Locked furniture retains exact fractional coordinates, arbitrary rotation and properties");
  assert.equal(a.items.length,3);assert.equal(a.components.placement,1);assert.equal(a.unplaced.length,0);
  assert(O.validate(plan,a.items,100,{walkwayM:.5}).valid,"Fixed furniture participates in collision and circulation checks");
  for(const moving of a.items.filter(i=>i.id!==fixed.id))assert(!O.overlap(O.corners(moving,100),O.corners(fixed,100)));
}
assert.equal(JSON.stringify(fixedRequests),originalFixedInput,"Optimization must not mutate caller-owned fixed requests");
lockedScenarios.push("mixed search preserves fixed pose and treats it as an initial obstacle");

const fixedAgain=O.optimize(plan,fixedRequests,100,{seed:2039,restarts:12});
assert.deepEqual(fixedResult.alternatives.map(a=>a.items),fixedAgain.alternatives.map(a=>a.items));
lockedScenarios.push("locked input remains deterministic for a fixed seed");

const allFixed=O.optimize(plan,[fixed],100,{seed:7,restarts:12,requirements:"desk centered"});
assert.equal(allFixed.alternatives.length,1);assert.equal(allFixed.attempts,1);assert.equal(allFixed.unplaced.length,0);
assert.deepEqual(allFixed.alternatives[0].items[0].x,fixed.x);assert.deepEqual(allFixed.alternatives[0].items[0].y,fixed.y);
assert.equal(allFixed.alternatives[0].items[0].rotation,fixed.rotation);assert.match(allFixed.explanation,/all requested furniture is locked/i);
lockedScenarios.push("all locked input returns one unchanged feasible arrangement");

for(const roomId of [undefined,""]) {
  const defaultRoom={...fixed};
  if(roomId===undefined)delete defaultRoom.roomId;else defaultRoom.roomId=roomId;
  const inferred=O.optimize(plan,[defaultRoom,{...items[2]}],100,{restarts:6});
  assert(inferred.alternatives.length>0);
  for(const a of inferred.alternatives) {
    const kept=a.items.find(i=>i.id===fixed.id);
    assert.equal(kept.roomId,"living","Resolve Any detected room from the complete fixed footprint");
    assert.equal(kept.x,fixed.x);assert.equal(kept.y,fixed.y);assert.equal(kept.rotation,fixed.rotation);
    assert.equal(O.validate(plan,a.items,100).valid,true);
  }
  assert.equal(defaultRoom.roomId,roomId,"Room inference must not change the caller input");
}
lockedScenarios.push("locked items with omitted or empty room assignments receive containing-room metadata without moving");

function expectFixedFailure(label,input,expectedError,usedPlan=plan,options={}) {
  const answer=O.optimize(usedPlan,input,100,{restarts:6,...options});
  assert.equal(answer.alternatives.length,0,label);assert.equal(answer.blockedByLockedItems,true,label);
  assert.equal(answer.attempts,0,label);assert(answer.lockedErrors.some(message=>expectedError.test(message)),`${label}: ${answer.lockedErrors}`);
  assert.equal(answer.unplaced.length,input.length);assert.match(answer.explanation,/locked furniture prevents optimization/i);
  assert(answer.unplaced.every(item=>/locked furniture/i.test(item.reason)));
  lockedScenarios.push(label);
}
expectFixedFailure("locked exterior crossing is rejected",[{...fixed,x:5,y:100}],/outside/);
expectFixedFailure("locked assigned-room mismatch is rejected",[{...fixed,roomId:"missing-room"}],/outside its room/);
expectFixedFailure("locked wall overlap is rejected",[{...fixed,x:415,y:250,widthM:.2,depthM:.2,rotation:0}],/intersects walls/,{...plan,walls:[rect(400,200,30,100)]});
expectFixedFailure("locked door overlap is rejected",[{...fixed,x:310,y:50,rotation:0}],/intersects doors/);
expectFixedFailure("locked fixture overlap is rejected",[{...fixed,x:50,y:240,widthM:.4,depthM:.4,rotation:0}],/intersects fixtures/);
expectFixedFailure("overlapping locked furniture is rejected",[fixed,{...fixed,id:"fixed-copy",x:481}],/overlaps/);
expectFixedFailure("locked nonfinite coordinates are rejected",[{...fixed,x:NaN}],/invalid dimensions or coordinates/);
expectFixedFailure("locked nonfinite y coordinates are rejected",[{...fixed,y:Infinity}],/invalid dimensions or coordinates/);
expectFixedFailure("locked NaN rotation is rejected rather than replaced with zero",[{...fixed,rotation:NaN}],/invalid dimensions or coordinates/);
expectFixedFailure("locked infinite rotation is rejected",[{...fixed,rotation:Infinity}],/invalid dimensions or coordinates/);
expectFixedFailure("locked invalid dimensions are rejected",[{...fixed,widthM:0}],/invalid dimensions or coordinates/);
expectFixedFailure("locked circulation blockage is rejected",[{...blocker,locked:true}],/disconnects|walking clearance/,corridor,{walkwayM:.6});
expectFixedFailure("room grammar cannot silently relocate locked furniture",[fixed],/outside its room/,plan,{requirements:"desk in bedroom"});

const partial=O.optimize(plan,[fixed,{...items[0],widthM:20,depthM:20}],100,{restarts:6});
assert.equal(partial.alternatives.length,1);assert.deepEqual(partial.alternatives[0].items[0],fixed);
assert.equal(partial.unplaced.length,1);assert.equal(partial.unplaced[0].id,items[0].id);assert.equal(partial.alternatives[0].components.placement,.5);
lockedScenarios.push("an impossible movable request never drops valid locked furniture");

const manyFixed=[fixed,{...fixed,id:"another-fixed",x:200,y:300}];
assert(O.different({items:[...manyFixed,{id:"moving",x:100,y:100,rotation:0}]},{items:[...manyFixed,{id:"moving",x:140,y:100,rotation:0}]},100),"Locked occupants must not dilute meaningful movable-item diversity");
assert(!O.different({items:[fixed]},{items:[{...fixed}]},100));
lockedScenarios.push("alternative diversity is measured among movable requests");

const explicitUnlocked=O.optimize(plan,items.map(i=>({...i,locked:false})),100,{seed:2039,restarts:12,requirements:"desk near window; keep 0.5 m walkway"});
const poses=answer=>answer.alternatives.map(a=>a.items.map(({id,x,y,rotation,roomId})=>({id,x,y,rotation,roomId})));
assert.deepEqual(poses(explicitUnlocked),poses(result));
lockedScenarios.push("explicit locked false preserves existing unlocked search results");

console.log(JSON.stringify({suite:"optimizer",passed:19+lockedScenarios.length,lockedScenarios,elapsedMs:Date.now()-started,alternatives:result.alternatives.map(a=>({objective:a.objective,score:a.score,items:a.items.length,routes:a.navigation.routes.length})),scope:"Synthetic fixtures exercise geometry/search only; not a learned-layout benchmark."},null,2));
