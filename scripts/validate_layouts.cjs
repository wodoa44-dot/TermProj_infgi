/* Real predicted-geometry stress check and fixtures for an independent oracle.
 * The image width=10m test calibration is an assumption, not measured truth.
 */
"use strict";
const fs=require("node:fs"),path=require("node:path"),{performance}=require("node:perf_hooks");
const O=require("../dist/optimizer.js");
const rect=(x,y,w,h)=>({polygon:[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]});
const samplePlans=JSON.parse(fs.readFileSync(path.join(__dirname,"../dist/data/floorplans.json"),"utf8")).samples;
const baseItems=[{id:"sofa",label:"Sofa",type:"sofa",widthM:2,depthM:.9},
  {id:"desk",label:"Desk",type:"desk",widthM:1.2,depthM:.6},
  {id:"chair",label:"Chair",type:"chair",widthM:.5,depthM:.5}];
const synthetic={id:"synthetic-oracle",name:"Independent rectangular-room fixture",imageSize:{width:620,height:520},
  rooms:[{...rect(10,10,600,500),id:"living",name:"Living room"}],doors:[rect(275,10,70,25)],walls:[],
  fixtures:[rect(10,200,60,80)],windows:[rect(100,10,80,5)]};
const cases=[];
for(const plan of [...samplePlans,synthetic]) {
  const room=[...plan.rooms].filter(r=>r.name==="Living room").sort((a,b)=>(b.areaPixels||0)-(a.areaPixels||0))[0]||plan.rooms[0];
  const ppm=plan.id==="synthetic-oracle"?100:plan.imageSize.width/10;
  const input=baseItems.map(i=>({...i,roomId:room.id,allowRotation:true,preference:i.type==="desk"?"near window":"against wall"}));
  const started=performance.now();
  const result=O.optimize(plan,input,ppm,{restarts:24,seed:2039,walkwayM:.5,requirements:"desk near window; keep 0.5 m walkway"});
  const elapsedMs=performance.now()-started;
  const checked=result.alternatives.map(a=>({...a,js_recheck:O.validate(plan,a.items,ppm,{walkwayM:.5})}));
  const record={id:plan.id,kind:plan.id==="synthetic-oracle"?"synthetic_known_geometry":"actual_cubicasa_model_prediction",
    calibration:{pixelsPerMeter:ppm,imageWidthM:plan.id==="synthetic-oracle"?6.2:10,
      status:plan.id==="synthetic-oracle"?"Synthetic exact dimensions":"ASSUMED TEST CALIBRATION, NOT REAL MEASURED SIZE"},
    selected_room:{id:room.id,name:room.name},input,elapsed_ms:Math.round(elapsedMs),
    alternatives_found:checked.length,alternatives:checked,unplaced:result.unplaced,explanation:result.explanation,
    algorithm:result.algorithm,attempts:result.attempts,plan};
  cases.push(record);
  process.stdout.write(JSON.stringify({id:record.id,ms:record.elapsed_ms,alternatives:checked.map(a=>({objective:a.objective,placed:a.items.length,
    unplaced:a.unplaced.length,valid:a.validation.valid,navigationErrors:a.navigation.errors,routes:a.navigation.routes.length,gridStepM:a.navigation.gridStepM}))})+"\n");
}
const output={measured_at:new Date().toISOString(),runtime:`Node ${process.version} / ${process.platform}`,cases,
  scope:"Bounded24-restart placement on3 actual model outputs plus independent synthetic fixture. No furniture-layout ground truth or measured physical floorplan scale exists; no learned layout accuracy is claimed.",
  limits:["CubiCasa polygons are predictions; geometric feasibility is conditional on their correctness.",
    "Physical image width10m is an explicit test assumption for real samples, not inferred or known ground truth.",
    "Grid BFS checks complete swept-square clearance but discretizes possible routes, so may miss feasible paths. It is not an accessibility or full door-swing model.",
    "Fewer alternatives or unplaced furniture is a bounded-search result, not proof of infeasibility."]};
// An explicit output preserves historical evidence when a new mask is tested.
const outputPath=process.argv[2]?path.resolve(process.argv[2]):path.join(__dirname,"../docs/layout_validation.json");
fs.writeFileSync(outputPath,JSON.stringify(output,null,2));
