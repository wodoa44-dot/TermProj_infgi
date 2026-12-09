/* DOM contract only: explicit canvas/image mocks are not visual browser proof. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const {JSDOM,VirtualConsole}=require("jsdom");
async function main(){
 const html=fs.readFileSync("WallPointRefinement.html","utf8"),errors=[],vc=new VirtualConsole();
 vc.on("jsdomError",e=>errors.push(e.message));vc.on("error",e=>errors.push(String(e)));
 const dom=new JSDOM(html,{runScripts:"dangerously",url:"https://offline.invalid/WallPointRefinement.html",virtualConsole:vc,beforeParse(w){
   w.Image=class{set src(value){queueMicrotask(()=>this.onload&&this.onload());}};
   w.HTMLCanvasElement.prototype.getContext=()=>({fillRect(){},drawImage(){},beginPath(){},arc(){},fill(){},stroke(){}});
 }});
 const w=dom.window,doc=w.document,$=id=>doc.getElementById(id),wait=()=>new Promise(r=>setImmediate(r));
 const change=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new w.Event("change",{bubbles:true}));};
 await wait();const data=JSON.parse($("study-data").textContent);let count=0;
 assert.equal($("left-model").value,"current_v2");assert.equal($("right-model").value,data.selectedModel);
 for(const group of ["fixedTest20","diagnostic3"]){
  change("cohort",group);await wait();assert.equal($("sample").options.length,data.groups[group].rows.length);
  assert.equal($("results-table").tBodies[0].rows.length,12);
  for(const row of data.groups[group].rows){
   change("sample",row.id);
   for(const view of ["final","probability","geometryProbability"]){
    change("view",view);await wait();count++;
    assert.match($("render-status").textContent,/Ready/);
    assert.equal($("right-canvas").width,row.workSize[1]);assert.equal($("right-canvas").height,row.workSize[0]);
    assert.match($("pixel-proof").textContent,/0 changed room pixels; 0 changed opening/);
   }
  }
 }
 for(const name of data.visualModels){
  change("left-model",name);change("right-model",name);await wait();
  assert.equal($("left-title").textContent,data.labels[name]);assert.equal($("right-title").textContent,data.labels[name]);
 }
 $("compare-prior").click();await wait();assert.equal($("left-model").value,"pretrained_system");
 $("export").click();assert.equal($("measurement-details").open,true);
 assert.equal(JSON.parse($("measurement-json").value).wallEquality.roomPixelDifferences,0);
 const sidebar=w.getComputedStyle(doc.querySelector("aside"));
 assert.equal(sidebar.overflowY,"auto");assert.equal(sidebar.position,"sticky");
 assert.equal(doc.querySelectorAll("script[src],link[rel=stylesheet],img[src^=http]").length,0);
 assert.equal(errors.length,0,errors.join("\n"));
 const result={checkedAtUtc:new Date().toISOString(),environment:"JSDOM26.1.0 with explicit image/canvas mocks",
  actualVisualRendering:false,cohortCaseViewCombinations:count,modelOptions:data.visualModels.length,
  measurementJsonControl:true,noRuntimeExternalAssets:true,errors,
  htmlSha256:crypto.createHash("sha256").update(html).digest("hex")};
 fs.writeFileSync("docs/wall_point_refinement/dom_validation.json",JSON.stringify(result,null,2)+"\n");
 console.log(JSON.stringify(result));w.close();
}
main().catch(e=>{console.error(e);process.exitCode=1;});
