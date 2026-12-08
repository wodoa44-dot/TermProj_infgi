"use strict";
/* Execute the real standalone scripts in a DOM fixture. This is an integration
 * contract check, not a visual browser/layout or neural accuracy measurement.
 */
const {test}=require("node:test"),assert=require("node:assert/strict"),fs=require("node:fs");
const {JSDOM,VirtualConsole}=require("jsdom");

async function until(predicate) {
  for(let i=0;i<150;i++){if(predicate())return;await new Promise(resolve=>setTimeout(resolve,20));}
  throw Error("The expected application state did not appear");
}
async function open(filename) {
  const errors=[],downloads=[],virtualConsole=new VirtualConsole();
  virtualConsole.on("jsdomError",error=>errors.push(error.message));
  const dom=new JSDOM(fs.readFileSync(filename,"utf8"),{
    url:"https://room-planner.test/"+filename,runScripts:"dangerously",pretendToBeVisual:true,virtualConsole,
    beforeParse(w){
      w.structuredClone=structuredClone;w.Blob=Blob;
      w.fetch=()=>{throw Error("Unexpected runtime network request");};
      w.matchMedia=query=>({matches:true,media:query,addEventListener(){},removeEventListener(){}});
      w.ResizeObserver=class{observe(){}disconnect(){}};
      w.HTMLElement.prototype.scrollIntoView=function(){};
      w.URL.createObjectURL=blob=>{downloads.push(blob);return "blob:test-export";};
      w.URL.revokeObjectURL=()=>{};
      w.HTMLAnchorElement.prototype.click=function(){};
    }
  });
  await until(()=>dom.window.document.getElementById("setup-next")&&dom.window.eval("floorState.plan!==null"));
  assert.deepEqual(errors,[]);
  return {dom,w:dom.window,errors,downloads};
}
function snapshot(w,expression){return JSON.parse(w.eval("JSON.stringify("+expression+")"));}

test("learned release uses trained geometry and labels user/model ownership",async()=>{
  const {dom,w,errors}=await open("RoomPlannerLearned.html");
  try {
    const data=JSON.parse(fs.readFileSync("dist/data/learned_samples.json","utf8"));
    assert.equal(w.ROOM_PLANNER_RELEASE.modelProfile,"learned_joint");
    for(const expected of data.samples){
      const select=w.document.getElementById("floor-sample-select");select.value=expected.id;
      select.dispatchEvent(new w.Event("change",{bubbles:true}));
      await until(()=>w.eval("floorState.plan.id")==expected.id);
      assert.deepEqual(snapshot(w,"floorState.plan.walls"),expected.walls);
      assert.equal(w.document.getElementById("structure-method").value,"learned_joint");
      assert.match(w.document.getElementById("structure-status").textContent,/Trained pilot walls are active/);
      assert.equal(w.document.getElementById("model-quality-note").hidden,false);
      assert.match(w.document.getElementById("detection-name").textContent,/Trained CNN/);
      assert.equal(w.document.getElementById("run-optimizer").disabled,true);
      assert.match(w.document.getElementById("setup-next").textContent,/measured scale/);
    }
    assert.match(w.document.querySelector(".user-control-header").textContent,/YOU CONTROL/);
    assert.match(w.document.querySelector(".optimization-panel").textContent,/LAYOUT SUGGESTIONS/);
    assert.ok(w.document.querySelector(".planner-sidebar #planner-requirements"));
    assert.deepEqual(errors,[]);
  } finally {dom.window.close();}
});

test("suggestions require explicit application and previews never enter saved/exported layouts",async()=>{
  const {dom,w,errors,downloads}=await open("RoomPlannerLearned.html");
  try {
    w.document.getElementById("room-new-width").value="5";
    w.document.getElementById("room-new-depth").value="4";
    w.document.getElementById("new-measured-room").click();
    await until(()=>w.eval("floorState.plan.id")==="measured-room");
    for(const type of ["Desk","Chair"]){
      const button=[...w.document.querySelectorAll(".furniture-option")].find(node=>node.textContent.includes(type));
      assert.ok(button,type+" exists");button.click();
    }
    assert.equal(w.document.getElementById("run-optimizer").disabled,false);
    const initial=snapshot(w,"floorState.furniture");
    w.document.getElementById("run-optimizer").click();
    await until(()=>w.eval("plannerExtra.result!==null&&!plannerExtra.busy"));
    const result=snapshot(w,"plannerExtra.result");
    assert.ok(result.alternatives.length>0);
    assert.deepEqual(snapshot(w,"floorState.furniture"),initial,"Generating suggestions must not move furniture");
    const preview=[...w.document.querySelectorAll(".layout-option button")].find(node=>node.textContent==="Preview layout");
    preview.click();
    assert.equal(w.document.getElementById("suggestion-preview-bar").hidden,false);
    assert.ok(w.document.getElementById("floor-suggestion-layer").children.length>0);
    assert.deepEqual(snapshot(w,"floorState.furniture"),initial,"Preview must not edit furniture");
    assert.deepEqual(snapshot(w,"makeLayoutRecord().furniture"),initial,"Save must retain actual furniture");
    w.document.getElementById("export-overlay").click();
    await until(()=>downloads.length>0);
    const svg=await downloads[0].text();
    assert.equal(svg.includes('id="floor-suggestion-layer"'),false,"SVG export excludes unaccepted suggestions");
    const expected=snapshot(w,"plannerExtra.preview.items");
    w.document.getElementById("apply-preview").click();
    assert.equal(w.document.getElementById("suggestion-preview-bar").hidden,true);
    assert.deepEqual(snapshot(w,"floorState.furniture").map(i=>[i.id,i.x,i.y,i.rotation]),expected.map(i=>[i.id,i.x,i.y,i.rotation]));
    assert.notDeepEqual(snapshot(w,"floorState.furniture"),initial);
    assert.match(w.document.getElementById("suggestions-state").textContent,/applied/);
    [...w.document.querySelectorAll(".layout-option button")].find(node=>node.textContent==="Preview layout").click();
    const requirements=w.document.getElementById("planner-requirements");requirements.value="desk against wall";
    requirements.dispatchEvent(new w.Event("input",{bubbles:true}));
    assert.equal(w.document.getElementById("suggestion-preview-bar").hidden,true);
    assert.equal(w.eval("plannerExtra.stale"),true);
    assert.deepEqual(errors,[]);
  } finally {dom.window.close();}
});

test("reference release retains pretrained model while sharing the clarified controls",async()=>{
  const {dom,w,errors}=await open("RoomPlanner.html");
  try {
    assert.equal(w.ROOM_PLANNER_RELEASE.modelProfile,"final");
    assert.equal(w.eval("floorState.plan.learnedModelSelection===undefined"),true);
    assert.equal(w.document.getElementById("model-quality-note").hidden,true);
    assert.match(w.document.getElementById("compare-model-link").href,/RoomPlannerLearned.html$/);
    assert.deepEqual(errors,[]);
  } finally {dom.window.close();}
});


test("native-data release loads all measured geometries and labels their comparison",async()=>{
  const {dom,w,errors}=await open("RoomPlannerAdapted.html");
  try {
    const data=JSON.parse(fs.readFileSync("dist/data/adapted_samples.json","utf8"));
    assert.equal(w.ROOM_PLANNER_RELEASE.modelProfile,"adapted");
    for(const expected of data.samples){
      const select=w.document.getElementById("floor-sample-select");select.value=expected.id;
      select.dispatchEvent(new w.Event("change",{bubbles:true}));
      await until(()=>w.eval("floorState.plan.id")===expected.id);
      assert.deepEqual(snapshot(w,"floorState.plan.walls"),expected.walls);
      assert.equal(w.eval("selectedLearnedStructure()"),true);
      assert.match(w.document.getElementById("detection-name").textContent,/Fine-tuned CNN\/HAWP heads/);
      assert.match(w.document.getElementById("model-quality-note").textContent,/Original-demo Wall IoU/);
      assert.ok(w.document.getElementById("compare-model-link").href.endsWith("RoomPlannerAdaptation.html"));
      assert.equal(w.document.getElementById("run-optimizer").disabled,true);
    }
    assert.match(w.document.querySelector(".user-control-header").textContent,/YOU CONTROL/);
    assert.match(w.document.querySelector(".optimization-panel").textContent,/LAYOUT SUGGESTIONS/);
    assert.deepEqual(errors,[]);
  } finally {dom.window.close();}
});

test("native-data preview keeps furniture fixed until explicit application",async()=>{
  const {dom,w,errors}=await open("RoomPlannerAdapted.html");
  try {
    w.document.getElementById("new-measured-room").click();
    await until(()=>w.eval("floorState.plan.id")==="measured-room");
    assert.equal(w.document.getElementById("detection-role").textContent,"YOUR GEOMETRY");
    for(const type of ["Desk","Chair"]){
      [...w.document.querySelectorAll(".furniture-option")].find(n=>n.textContent.includes(type)).click();
    }
    const before=snapshot(w,"floorState.furniture");
    w.document.getElementById("run-optimizer").click();
    await until(()=>w.eval("plannerExtra.result!==null&&!plannerExtra.busy"));
    assert.deepEqual(snapshot(w,"floorState.furniture"),before);
    [...w.document.querySelectorAll(".layout-option button")].find(n=>n.textContent==="Preview layout").click();
    assert.deepEqual(snapshot(w,"floorState.furniture"),before);
    assert.deepEqual(snapshot(w,"makeLayoutRecord().furniture"),before);
    const wanted=snapshot(w,"plannerExtra.preview.items").map(i=>[i.id,i.x,i.y,i.rotation]);
    w.document.getElementById("apply-preview").click();
    assert.deepEqual(snapshot(w,"floorState.furniture").map(i=>[i.id,i.x,i.y,i.rotation]),wanted);
    assert.deepEqual(errors,[]);
  } finally {dom.window.close();}
});
