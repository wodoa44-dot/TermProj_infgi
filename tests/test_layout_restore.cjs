/* Regression: exporting/restoring a layout must retain unplaced requests,
 * generated scores, scale and requirements without carrying another plan's results. */
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
let app=fs.readFileSync("dist/app.js","utf8"),planner=fs.readFileSync("dist/planner-ui.js","utf8");
app=app.slice(0,app.lastIndexOf("initializeEvents();"));planner=planner.slice(0,planner.lastIndexOf("extraPlannerUI();"));
const fields={"planner-requirements":{value:"desk near window"},"walkway-width":{value:"0.7"},"optimizer-status":{textContent:"",classList:{contains:()=>false}}};
vm.runInNewContext(app+planner+`
  showAlternatives=()=>{};renderUnplaced=()=>{};
  floorState.plan={id:'plan-a',image:'data:image/png;base64,AA==',imageSize:{width:600,height:500},rooms:[]};
  floorState.pixelsPerMeter=100;
  floorState.furniture=[{id:'desk',widthM:1.2,depthM:.6,x:100,y:200,rotation:90}];
  plannerExtra.requests=[...floorState.furniture,{id:'large',widthM:10,depthM:10}];
  plannerExtra.result={algorithm:'test fixture',alternatives:[{score:88.5,items:floorState.furniture}],unplaced:[{id:'large',reason:'Does not fit'}]};
  const record=JSON.parse(JSON.stringify(makeLayoutRecord()));
  assert.equal(record.optimization.result.alternatives[0].score,88.5);
  assert.equal(record.optimization.result.unplaced[0].id,'large');
  assert.equal(record.optimization.requests.length,2);
  assert.equal(record.plan.pixelsPerMeter,100);
  resetExtraPlanner();assert.equal(plannerExtra.result,null);assert.equal(plannerExtra.requests.length,0);
  restoreOptimizationRecord(record);
  assert.equal(plannerExtra.result.alternatives[0].score,88.5);
  assert.equal(plannerExtra.requests.length,2);
  assert.equal(element('planner-requirements').value,'desk near window');
  assert.equal(Number(element('walkway-width').value),.7);
`,{assert,console,localStorage:{getItem:()=>null},document:{getElementById:id=>fields[id]},setTimeout,clearTimeout});
console.log("PASS: saved scores, unplaced requests, measured scale and parser requirements survive JSON restore; plan changes clear previous results.");
