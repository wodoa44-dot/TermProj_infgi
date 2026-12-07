"use strict";
/* Actual standalone payload -> selected sample -> renderer and planner input.
 * This deliberately forbids fetch, catching regressions that require assets or
 * silently load the historical semantic geometry instead of the final output.
 */
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("RoomPlanner.html","utf8");
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match=>match[1]);
for(const script of scripts)new vm.Script(script);
assert.equal(/<script[^>]+src=|<link[^>]+rel="stylesheet"/.test(html),false);
const payload=scripts.find(script=>script.includes("window.FIELDWORK_DATA=hydrateRooms("));
assert.ok(payload,"Standalone must embed all prediction/image payloads");
let app=fs.readFileSync("dist/app.js","utf8"),planner=fs.readFileSync("dist/planner-ui.js","utf8"),structure=fs.readFileSync("dist/structure-ui.js","utf8");
app=app.slice(0,app.lastIndexOf("initializeEvents();"));
planner=planner.slice(0,planner.lastIndexOf("extraPlannerUI();"));
structure=structure.slice(0,structure.lastIndexOf("initializeStructureUI();"));
class NodeFixture{
  constructor(){this.value="";this.textContent="";this.children=[];this.disabled=false;this.checked=false;this.hidden=false;this.attributes={};this.classList={contains:()=>false,remove:()=>{}};}
  replaceChildren(...nodes){this.children=nodes;}append(...nodes){this.children.push(...nodes);}appendChild(node){this.children.push(node);}setAttribute(k,v){this.attributes[k]=String(v);}
}
const fields=new Map(),field=id=>{if(!fields.has(id))fields.set(id,new NodeFixture());return fields.get(id);};
const manifest=JSON.parse(fs.readFileSync("dist/data/final_samples.json","utf8"));
const normalize=value=>JSON.parse(JSON.stringify(value));
const context={assert,console,structuredClone,manifest,normalize,window:{},performance,LayoutOptimizer:{...require('../dist/optimizer.js')},
 document:{getElementById:field,createElement:()=>new NodeFixture(),createElementNS:()=>new NodeFixture()},
 localStorage:{getItem:()=>null},Option:class extends NodeFixture{constructor(label,value){super();this.textContent=label;this.value=value;}},
 fetch:()=>{throw Error("Unexpected runtime download");},setTimeout,clearTimeout};
async function main(){
  await vm.runInNewContext(payload+app+planner+structure+`\n(async()=>{
    let renderedWalls=null,plannerWalls=null;
    renderFurniturePalette=()=>{};updateFloorMethod=()=>{};updateScaleStatus=()=>{};refreshFloor=()=>{};
    renderFloorGeometry=()=>{renderedWalls=normalize(floorState.plan.walls);};
    resetExtraPlanner=()=>{};showAlternatives=()=>{};renderUnplaced=()=>{};
    element('structure-method').value='graph_guarded';
    structureState.fragments=window.FIELDWORK_DATA['data/fragment_samples.json'];
    for(const expected of manifest.samples){
      await loadFloorManifest();
      const sample=floorState.samples.find(item=>item.id===expected.id);
      await loadFloorPlan(sample,'precomputed');
      assert.deepEqual(normalize(floorState.plan.walls),expected.walls);
      assert.deepEqual(renderedWalls,expected.walls);
      assert.equal(floorState.pixelsPerMeter,null);
      assert.ok(floorState.plan.image.startsWith('data:image/png;base64,'));
      refreshStructureOverlay();
      assert.match(element('structure-status').textContent,/Final project selection is active/);
      assert.equal(element('structure-apply').textContent,'Final walls active');
      assert.match(element('floor-model-status').textContent,/graph-guarded walls active/);
      floorState.plan.walls.push({id:'user-correction',manual:true,polygon:[[0,0],[3,0],[3,3]]});
      assert.equal(sample.walls.length,expected.walls.length,'Editing must not mutate the bundled prediction');
      await loadFloorPlan(sample,'precomputed');
      floorState.pixelsPerMeter=100; // Explicit fixture calibration; no physical claim about the source plan.
      floorState.furniture=[{id:'request',widthM:1,depthM:.6}];
      LayoutOptimizer.optimize=(plan)=>{plannerWalls=normalize(plan.walls);return {alternatives:[],unplaced:[],explanation:'Explicit planner input spy, not an accuracy test'};};
      await runAutomaticPlanner();
      assert.deepEqual(plannerWalls,expected.walls,'The actual UI planner handler must receive final obstacles');
      const saved=normalize(makeLayoutRecord());
      assert.deepEqual(saved.plan.walls,expected.walls);
      assert.equal(saved.plan.finalModelSelection.modelId,manifest.model.finalModelId);
    }
    console.log('PASS: all 3 final samples load, render, reach the planner and survive export without fetch; original predictions stay immutable.');
  })()`,context);
}
main().catch(error=>{console.error(error);process.exitCode=1;});
