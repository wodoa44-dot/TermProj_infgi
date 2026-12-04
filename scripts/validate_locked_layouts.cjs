/* Generate known-scale locked-furniture cases for an independent GEOS oracle.
 * These are synthetic geometry tests, not model or learned-layout accuracy.
 */
"use strict";
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const {performance} = require("node:perf_hooks");
const O = require("../dist/optimizer.js");
const root = path.join(__dirname, "..");
const rect = (x,y,w,h) => ({polygon:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]});
const plan = {imageSize:{width:620,height:520},rooms:[{...rect(10,10,600,500),id:"living",name:"Living room"}],
  doors:[rect(275,10,70,25)],walls:[],fixtures:[rect(10,200,60,80)],windows:[rect(100,10,80,5)]};
const fixed = {id:"fixed-desk",label:"Fixed desk",type:"desk",widthM:1.2,depthM:.6,
  x:170.25,y:125.75,rotation:45,roomId:"living",locked:true,allowRotation:true};
const movable = [
  {id:"sofa",label:"Sofa",type:"sofa",widthM:2,depthM:.9,roomId:"living"},
  {id:"chair",label:"Chair",type:"chair",widthM:.5,depthM:.5,roomId:"living"}
];
const holed = {...plan,rooms:[{...plan.rooms[0],holes:[rect(270,250,60,60).polygon]}]};
const secondFixed = {...fixed,id:"fixed-wardrobe",label:"Fixed wardrobe",type:"wardrobe",
  widthM:1.2,depthM:.6,x:520.5,y:370.25,rotation:90};
const unassignedFixed = {...fixed};
delete unassignedFixed.roomId;
const corridor = {imageSize:{width:600,height:200},rooms:[{...rect(1,1,598,198),id:"hall"}],
  doors:[rect(1,50,20,80),rect(579,50,20,80)],walls:[],fixtures:[],windows:[]};
const specs = [
  {id:"rotated-fixed-desk",plan,input:[fixed,...movable],expectedValid:true},
  {id:"locked-with-any-room-assignment",plan,input:[unassignedFixed,...movable],expectedValid:true},
  {id:"two-fixed-items-and-room-hole",plan:holed,input:[fixed,secondFixed,...movable],expectedValid:true},
  {id:"all-items-locked",plan,input:[fixed,secondFixed],expectedValid:true,expectedAlternatives:1},
  {id:"locked-outside-room",plan,input:[{...fixed,x:5,y:5}],expectedValid:false},
  {id:"locked-door-overlap",plan,input:[{...fixed,x:310,y:30,rotation:0}],expectedValid:false},
  {id:"locked-fixture-overlap",plan,input:[{...fixed,x:45,y:240,rotation:0}],expectedValid:false},
  {id:"locked-hole-overlap",plan:holed,input:[{...fixed,x:300,y:280,rotation:0}],expectedValid:false},
  {id:"locked-items-overlap",plan,input:[fixed,{...fixed,id:"fixed-copy",x:171}],expectedValid:false},
  {id:"locked-corridor-blockage",plan:corridor,walkwayM:.6,
    input:[{id:"barrier",label:"Fixed barrier",type:"wardrobe",widthM:.5,depthM:1.5,
      x:300,y:100,rotation:0,roomId:"hall",locked:true}],expectedValid:false,expectedFailure:"circulation"}
];
const cases = specs.map(spec => {
  const walkwayM = spec.walkwayM || .5, started = performance.now();
  const result = O.optimize(spec.plan,spec.input,100,{seed:2039,restarts:12,walkwayM});
  return {...spec,kind:"synthetic_known_geometry",calibration:{pixelsPerMeter:100,status:"Synthetic exact dimensions"},
    walkwayM,elapsed_ms:Math.round(performance.now()-started),alternatives:result.alternatives,
    explanation:result.explanation,blockedByLockedItems:result.blockedByLockedItems || false,
    lockedErrors:result.lockedErrors || []};
});
const report = {measured_at:new Date().toISOString(),runtime:`Node ${process.version} / ${process.platform}`,
  optimizer_sha256:crypto.createHash("sha256").update(fs.readFileSync(path.join(root,"dist/optimizer.js"),"utf8").replace(/\r\n/g,"\n")).digest("hex"),
  optimizer_hash_format:"UTF-8 with LF line endings",
  scope:"Synthetic exact-scale locked-furniture regressions; no segmentation or learned-layout quality claim.",cases};
fs.writeFileSync(path.join(root,"docs/locked_layout_validation.json"),JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(cases.map(c=>({id:c.id,alternatives:c.alternatives.length,
  blockedByLockedItems:c.blockedByLockedItems,elapsed_ms:c.elapsed_ms})),null,2));
