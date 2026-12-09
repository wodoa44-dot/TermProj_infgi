/* Mock rendering tests; public visual browser verification is recorded separately. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const {JSDOM,VirtualConsole}=require("jsdom");
async function main(){
 const html=fs.readFileSync("RoomPlannerGraphComparison.html","utf8"),errors=[],vc=new VirtualConsole();
 vc.on("jsdomError",e=>errors.push(e.message));
 const dom=new JSDOM(html,{runScripts:"dangerously",url:"https://offline.invalid/RoomPlannerGraphComparison.html",virtualConsole:vc,beforeParse(w){
  w.Image=class{set src(v){queueMicrotask(()=>this.onload?.());}};
  w.HTMLCanvasElement.prototype.getContext=()=>new Proxy({},{get:(t,k)=>k in t?t[k]:(()=>{}),set:(t,k,v)=>(t[k]=v,true)});
 }});
 const w=dom.window,$=id=>w.document.getElementById(id),wait=()=>new Promise(r=>setImmediate(r));
 const change=(id,value)=>{$(id).value=String(value);$(id).dispatchEvent(new w.Event("change",{bubbles:true}));};
 await wait();let states=0;
 const d=JSON.parse($("layout-data").textContent);assert.equal(d.cases.length,3);
 for(let i=0;i<3;i++)for(const seed of [2039,2040,2041])for(const goal of ["space","circulation","balance"]){
  change("case",i);change("seed",seed);change("objective",goal);await wait();states++;
  assert.match($("status").textContent,new RegExp(d.cases[i].id));
  assert.match($("right-metrics").textContent,/4\/4 placed · Own-input oracle: pass · Common graph: pass · Route errors: 0 · Front errors: 0/);
 }
 for(const arm of ["current_v2","refined_mask","refined_graph"]){change("left",arm);change("right",arm);await wait();assert.ok($("right-title").textContent.length);}
 $("details-button").click();assert.equal($("measurements").hidden,false);
 const m=JSON.parse($("measurements").value);assert.equal(m.right.a.items.length,4);assert.equal(m.seed,2041);
 for(const id of ["fronts","routes","additions"]){$(id).checked=false;$(id).dispatchEvent(new w.Event("change"));}await wait();
 assert.equal($("aggregate").rows.length,3);assert.equal($("per-run").rows.length,27);
 assert.equal(w.document.querySelectorAll("script[src],link[rel=stylesheet]").length,0);assert.equal(errors.length,0,errors.join("\n"));
 const record={checkedAtUtc:new Date().toISOString(),environment:"JSDOM26.1.0 with explicit image/canvas mocks",actualVisualRendering:false,
  caseSeedObjectiveStates:states,arms:3,embeddedAlternatives:81,selectedMeasurementJson:true,errors,
  htmlSha256:crypto.createHash("sha256").update(html).digest("hex")};
 fs.writeFileSync("docs/graph_planner_integration/comparison_dom_validation.json",JSON.stringify(record,null,2)+"\n");
 console.log(JSON.stringify(record));w.close();
}
main().catch(error=>{console.error(error);process.exitCode=1;});
