/* Verify offline report controls in JSDOM. Canvas/image mocks do not prove rendering. */
"use strict";
const fs=require("node:fs");
const assert=require("node:assert/strict");
const {JSDOM,VirtualConsole}=require("jsdom");
async function main(){
 const html=fs.readFileSync("JunctionRepair.html","utf8"),errors=[];
 const consoleProxy=new VirtualConsole();
 consoleProxy.on("jsdomError",e=>errors.push(e.message));
 consoleProxy.on("error",e=>errors.push(String(e)));
 const dom=new JSDOM(html,{runScripts:"dangerously",url:"https://offline.invalid/JunctionRepair.html",
  virtualConsole:consoleProxy,beforeParse(w){
   w.Image=class{set src(value){this._src=value;queueMicrotask(()=>{if(this.onload)this.onload();});}get src(){return this._src;}};
   w.HTMLCanvasElement.prototype.getContext=function(){return {fillRect(){},drawImage(){},beginPath(){},arc(){},fill(){},stroke(){}};};
   w.URL.createObjectURL=()=>"blob:measurement-export";w.URL.revokeObjectURL=()=>{};
   w.HTMLAnchorElement.prototype.click=function(){w.__exportName=this.download;};
  }});
 const w=dom.window,doc=w.document,$=id=>doc.getElementById(id);
 const wait=()=>new Promise(resolve=>setImmediate(resolve));
 const change=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new w.Event("change",{bubbles:true}));};
 await wait();
 const data=JSON.parse($("repair-data").textContent);
 assert.equal(Object.keys(data.groups.fixedTest20.aggregate).length,16);
 assert.equal($("final-table").tBodies[0].rows.length,16);
 assert.equal($("left-model").options.length,10);
 assert.equal($("right-model").options.length,10);
 assert.equal($("left-model").value,"hawp_previous");
 assert.equal($("right-model").value,"repaired_integrated");
 assert.match($("render-status").textContent,/Ready/);
 let combinations=0;
 for(const group of ["fixedTest20","diagnostic3"]){
  change("cohort",group);await wait();
  assert.equal($("sample").options.length,data.groups[group].rows.length);
  for(const row of data.groups[group].rows){
   change("sample",row.id);
   for(const stage of ["raw","final"]){
    change("stage",stage);
    for(const view of ["structure","probability","proposalProbability"]){
     change("view",view);await wait();combinations++;
     assert.match($("render-status").textContent,/Ready/);
     assert.equal($("right-canvas").width,row.workSize[1]);
     assert.equal($("right-canvas").height,row.workSize[0]);
    }
   }
  }
 }
 for(const name of data.visualModels){
  change("left-model",name);change("right-model",name);await wait();
  assert.equal($("left-title").textContent,data.labels[name]);
  assert.equal($("right-title").textContent,data.labels[name]);
 }
 change("left-model","hawp_previous");change("right-model","repaired_integrated");
 change("view","proposalProbability");await wait();
 assert.match($("right-metrics").textContent,/official proposal head/);
 assert.match($("right-metrics").textContent,/Actual proposal/);
 $("truth").click();$("points").click();await wait();
 $("export").click();assert.match(w.__exportName,/junction-repair-cubicasa_03\.json/);
 const sidebar=doc.querySelector("aside"),style=w.getComputedStyle(sidebar);
 assert.equal(style.overflowY,"auto");assert.equal(style.position,"sticky");
 assert.equal(doc.querySelectorAll("script[src],link[rel=stylesheet],img[src^=http]").length,0);
 assert.equal(doc.querySelectorAll("#hawp-chart svg,#fusion-chart svg").length,2);
 assert.equal(errors.length,0,errors.join("\n"));
 const result={checkedAtUtc:new Date().toISOString(),environment:"JSDOM 26.1.0 with explicit canvas/image mocks",
  actualVisualRendering:false,cohortCaseStageViewCombinations:combinations,modelControlOptions:10,
  noRuntimeExternalAssets:true,measurementExport:true,errors,
  htmlSha256:require("node:crypto").createHash("sha256").update(html).digest("hex")};
 fs.writeFileSync("docs/junction_repair/dom_validation.json",JSON.stringify(result,null,2)+"\n");
 console.log(JSON.stringify(result));w.close();
}
main().catch(error=>{console.error(error);process.exitCode=1;});
