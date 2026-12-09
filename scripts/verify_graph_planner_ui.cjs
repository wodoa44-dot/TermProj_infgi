/* Real optimizer + mocked DOM/canvas integration. This is not visual browser proof. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const {JSDOM,VirtualConsole}=require("jsdom");
async function main(){
 const html=fs.readFileSync("RoomPlannerGraph.html","utf8"),errors=[],fetches=[],blobs=[],anchorDownloads=[],vc=new VirtualConsole();
 vc.on("jsdomError",e=>errors.push(e.message));vc.on("error",e=>errors.push(String(e)));
 const dom=new JSDOM(html,{runScripts:"dangerously",pretendToBeVisual:true,url:"https://offline.invalid/RoomPlannerGraph.html",
  virtualConsole:vc,beforeParse(w){
   w.structuredClone=structuredClone;w.HTMLElement.prototype.scrollIntoView=function(){};w.fetch=async url=>{fetches.push(String(url));throw Error("Unexpected runtime asset request");};
   w.URL.createObjectURL=blob=>{blobs.push(blob);return "blob:explicit-test-stub-"+blobs.length;};w.URL.revokeObjectURL=()=>{};
   w.HTMLAnchorElement.prototype.click=function(){anchorDownloads.push({name:this.download,href:this.href});};
   w.Image=class{set src(v){this.naturalWidth=2319;this.naturalHeight=1555;queueMicrotask(()=>this.onload?.());}};
   w.HTMLCanvasElement.prototype.getContext=function(){return new Proxy({},{get:(t,k)=>k in t?t[k]:(()=>{}),set:(t,k,v)=>(t[k]=v,true)});};
  }});
 const w=dom.window,doc=w.document,$=id=>doc.getElementById(id),wait=()=>new Promise(r=>setImmediate(r));
 for(let n=0;n<20;n++){await wait();if(w.eval("!!floorState.plan && !!graphPlannerUI.demo"))break;}
 assert.ok(w.eval("floorState.plan && graphPlannerUI.demo"));assert.equal($("graph-wall-version").value,"refined_graph");
 assert.equal($("floor-sample-select").options.length,4);assert.match($("graph-active-summary").textContent,/90 connected model edges/);
 assert.equal($("graph-planner-layer").querySelectorAll("line").length,90);
 const source=JSON.parse(w.eval("JSON.stringify(floorState.plan.wallGeometryVersions)"));
 const initial=w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})");
 const changed=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new w.Event("change",{bubbles:true}));};
 for(const version of ["current_v2","refined_mask","refined_graph"]){
  changed("graph-wall-version",version);await wait();
  assert.equal(w.eval("JSON.stringify(floorState.plan.walls)"),JSON.stringify(source[version].walls));
  assert.equal(w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})"),initial);
 }
 $("graph-load-requests").click();await wait();assert.equal(w.eval("floorState.furniture.length"),4);
 assert.equal(w.eval("floorState.pixelsPerMeter"),231.9);assert.match($("graph-demo-status").textContent,/ASSUMED/);
 assert.equal(w.eval("floorState.reference"),null);
 const preserved=w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})");
 // A reviewed user mark, front-use specification and manual wall correction survive source changes.
 w.eval("floorState.plan.doors[0].swing={reviewed:true,hinge:[10,10],closedTip:[100,10],sweepDeg:90,marginM:.05,thicknessM:.04};floorState.plan.walls.push({id:'manual-test',classId:2,manual:true,polygon:[[0,0],[1,0],[1,1],[0,1]]});");
 const beforeMark=w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})");
 changed("graph-wall-version","current_v2");await wait();
 assert.equal(w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})"),beforeMark);
 assert.equal(w.eval("floorState.plan.walls.filter(w=>w.manual).length"),1);
 // Remove only the synthetic unit-test edits before running the real benchmark request.
 w.eval("delete floorState.plan.doors[0].swing;floorState.plan.walls=floorState.plan.walls.filter(w=>!w.manual);");
 changed("graph-wall-version","refined_graph");await wait();
 assert.equal(w.eval("JSON.stringify({furniture:floorState.furniture,scale:floorState.pixelsPerMeter,doors:floorState.plan.doors})"),preserved);
 const beforeSearch=w.eval("JSON.stringify(floorState.furniture)");
 await w.runAutomaticPlanner();await wait();
 assert.equal(w.eval("JSON.stringify(floorState.furniture)"),beforeSearch);
 assert.equal(w.eval("plannerExtra.result.alternatives.length"),3);assert.equal(w.eval("plannerExtra.stale"),false);
 const results=w.eval("JSON.stringify(plannerExtra.result.alternatives)");
 const buttons=()=>[...doc.querySelectorAll("button")];
 buttons().find(b=>b.textContent==="Preview layout").click();await wait();
 assert.equal(w.eval("JSON.stringify(floorState.furniture)"),beforeSearch);
 assert.ok(w.eval("!!plannerExtra.preview"));
 buttons().find(b=>b.textContent==="Apply to my layout").click();await wait();
 assert.notEqual(w.eval("JSON.stringify(floorState.furniture)"),beforeSearch);
 assert.equal(w.eval("LayoutOptimizer.validate(floorState.plan,floorState.furniture,floorState.pixelsPerMeter,{walkwayM:.5}).valid"),true);
 await w.runAutomaticPlanner();await wait();assert.equal(w.eval("JSON.stringify(plannerExtra.result.alternatives)"),results);
 $("planner-show-3d").click();await wait();assert.equal($("planner-3d").hidden,false);
 w.saveFloorLayout();assert.ok(w.localStorage.getItem("fieldwork-room-layout-graph-v1"));
 assert.equal(w.localStorage.getItem("fieldwork-room-layout-v1"),null);
 const saved=JSON.parse(w.localStorage.getItem("fieldwork-room-layout-graph-v1"));
 assert.equal(saved.plan.graphPlannerVersion,"refined_graph");assert.equal(saved.plan.wallGraph.edges.length,90);
 await w.loadSavedLayout();await wait();assert.equal($("graph-wall-version").value,"refined_graph");
 const captured=[];w.downloadArtifact=(content,name,type)=>captured.push({content,name,type});
 w.exportFloorLayout();$("export-overlay").click();assert.equal(captured.length,1);assert.equal(blobs.length,1);
 const json=await new Promise((resolve,reject)=>{const reader=new w.FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsText(blobs[0]);});
 assert.equal(JSON.parse(json).plan.wallGraph.edges.length,90);assert.equal(anchorDownloads.length,1);
 assert.ok(captured.some(c=>c.type.includes("svg")&&c.content.includes("graph-planner-layer")));
 assert.equal(fetches.length,0);assert.equal(doc.querySelectorAll("script[src],link[rel=stylesheet]").length,0);
 assert.equal(errors.length,0,errors.join("\n"));assert.match(html,/@media\(min-width:701px\)\{\.planner-sidebar\{[^}]*overflow-y:auto/);
 const result={checkedAtUtc:new Date().toISOString(),environment:"JSDOM26.1.0; explicit Image/canvas and download mocks",
  actualVisualRendering:false,actualUnmodifiedOptimizerExecuted:true,geometryVersionsChecked:3,
  modelEdgesDrawn:90,scaleFurnitureSwingAndManualEditsPreserved:true,frontUseRequests:4,
  sameSeedRepeatIdentical:true,previewDoesNotApply:true,explicitApplyValidated:true,
  saveRestoreWithSeparateStorageKey:true,jsonAndSvgContentsVerified:true,threeDControl:true,
  runtimeAssetRequests:fetches,errors,htmlSha256:crypto.createHash("sha256").update(html).digest("hex")};
 fs.writeFileSync("docs/graph_planner_integration/ui_validation.json",JSON.stringify(result,null,2)+"\n");
 console.log(JSON.stringify(result));w.close();
}
main().catch(error=>{console.error(error);process.exitCode=1;});
