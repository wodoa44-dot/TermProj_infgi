/* DOM behavior checks use explicit image/canvas mocks, not visual browser proof. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const {JSDOM,VirtualConsole}=require("jsdom");
async function main(){
 const html=fs.readFileSync("WallGraphIntegration.html","utf8"),errors=[],vc=new VirtualConsole();
 vc.on("jsdomError",e=>errors.push(e.message));vc.on("error",e=>errors.push(String(e)));
 let drawnEdges=0;
 const dom=new JSDOM(html,{runScripts:"dangerously",url:"https://offline.invalid/WallGraphIntegration.html",virtualConsole:vc,beforeParse(w){
  w.Image=class{set src(value){queueMicrotask(()=>this.onload&&this.onload());}};
  w.HTMLCanvasElement.prototype.getContext=()=>({fillRect(){},drawImage(){},beginPath(){},arc(){},fill(){},stroke(){},moveTo(){},lineTo(){drawnEdges++;}});
 }});
 const w=dom.window,doc=w.document,$=id=>doc.getElementById(id),wait=()=>new Promise(r=>setImmediate(r));
 const change=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new w.Event("change",{bubbles:true}));};
 await wait();const data=JSON.parse($("graph-data").textContent);let count=0;
 assert.equal($("left").value,"locked");assert.equal($("right").value,"integrated");
 assert.equal($("left").options.length,5);assert.equal($("right").options.length,5);
 assert.match($("point-summary").textContent,/73\.69% → 73\.69%/);
 for(const cohort of ["fixedTest20","diagnostic3"]){
  change("cohort",cohort);await wait();
  assert.equal($("case").options.length,data.groups[cohort].rows.length);
  assert.equal($("metrics-table").rows.length,6);
  for(let i=0;i<data.groups[cohort].rows.length;i++){
   const r=data.groups[cohort].rows[i];change("case",String(i));
   for(const view of ["graph","wall","neural","graphInput"]){
    change("view",view);await wait();count++;
    assert.match($("case-status").textContent,new RegExp(r.id));
    assert.equal($("right-canvas").width,r.workSize[1]);assert.equal($("right-canvas").height,r.workSize[0]);
    assert.match($("case-status").textContent,/0 vector pixels in protected openings · 0 outside wall support/);
   }
  }
 }
 for(const name of data.visual){
  change("left",name);change("right",name);await wait();
  assert.equal($("left-title").textContent,data.labels[name]);assert.equal($("right-title").textContent,data.labels[name]);
 }
 $("truth").checked=true;$("truth").dispatchEvent(new w.Event("change"));await wait();
 $("support").checked=false;$("support").dispatchEvent(new w.Event("change"));await wait();
 $("show-json").click();assert.equal($("case-json").hidden,false);
 const measured=JSON.parse($("case-json").value);
 assert.equal(measured.left.graph.edges.length,measured.left.metrics.graphEdges);
 assert.equal(measured.right.graph.nodes.length,measured.right.metrics.graphNodes);
 assert.equal(measured.neuralProbabilitiesBitwiseUnchanged,true);assert.equal("images" in measured.left,false);
 $("show-json").click();assert.equal($("case-json").hidden,true);
 const sidebar=w.getComputedStyle(doc.querySelector("aside"));assert.equal(sidebar.overflowY,"auto");assert.equal(sidebar.position,"sticky");
 assert.equal(doc.querySelectorAll("script[src],link[rel=stylesheet],img[src^=http]").length,0);
 assert.equal($("search-table").rows.length,12);assert.ok(drawnEdges>0);assert.equal(errors.length,0,errors.join("\n"));
 const result={checkedAtUtc:new Date().toISOString(),environment:"JSDOM26.1.0 with explicit image/canvas mocks",
  actualVisualRendering:false,cohortCaseViewCombinations:count,visualArms:data.visual.length,measuredArms:6,
  realNodeEdgesRoutedToCanvas:true,readOnlyGraphJsonControl:true,frozenPointLabelCorrect:true,
  independentScrollCss:true,noRuntimeExternalAssets:true,errors,
  htmlSha256:crypto.createHash("sha256").update(html).digest("hex")};
 fs.writeFileSync("docs/wall_graph_integration/dom_validation.json",JSON.stringify(result,null,2)+"\n");
 console.log(JSON.stringify(result));w.close();
}
main().catch(e=>{console.error(e);process.exitCode=1;});
