/* Verify offline report controls. Canvas drawing and image events are mocked;
 * this is a DOM contract check, not a visual-browser or pixel-rendering claim. */
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {JSDOM,VirtualConsole}=require("jsdom");
const root=path.resolve(__dirname,".."),html=fs.readFileSync(path.join(root,"ModelAblation.html"),"utf8"),errors=[];
assert(!/<script[^>]+src\s*=/i.test(html));
assert(!/<link[^>]+(?:stylesheet|preload)/i.test(html));
const vc=new VirtualConsole();vc.on("jsdomError",error=>errors.push(String(error)));
const dom=new JSDOM(html,{runScripts:"dangerously",url:"https://offline.invalid/ModelAblation.html",virtualConsole:vc,
 beforeParse(window){
  window.Image=class{set src(value){assert(value.startsWith("data:image/"));this.naturalWidth=768;this.naturalHeight=768;
   if(value.startsWith("data:image/png;")){const bytes=Buffer.from(value.split(",")[1],"base64");this.naturalWidth=bytes.readUInt32BE(16);this.naturalHeight=bytes.readUInt32BE(20);}
   queueMicrotask(()=>this.onload&&this.onload());}};
  window.HTMLCanvasElement.prototype.getContext=function(){return{
   drawImage(){},fillRect(){},clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},fill(){},arc(){},fillText(){},putImageData(){},
   createImageData(w,h){return{data:new Uint8ClampedArray(w*h*4)};},
   getImageData(x,y,w,h){return{data:new Uint8ClampedArray(w*h*4)};}
  };};
 }});
const doc=dom.window.document,el=id=>doc.getElementById(id),tick=()=>new Promise(resolve=>setImmediate(resolve));
function set(id,value){el(id).value=value;el(id).dispatchEvent(new dom.window.Event("change",{bubbles:true}));}
(async()=>{
 await tick();await tick();assert.equal(errors.length,0,errors.join("\n"));
 const data=JSON.parse(el("report-data").textContent);
 assert.equal(data.images.length,23);assert.equal(Object.keys(data.labels).length,11);
 assert.equal(el("training-rows").children.length,3);assert.equal(el("native-audit-rows").children.length,6);
 let scenes=0;
 for(const [cohort,count]of[["fixedTest20",20],["diagnostic3",3]]){
  set("cohort",cohort);await tick();
  assert.equal(el("case").options.length,count);
  assert.equal(el("common-rows").children.length,11);
  assert.equal(el("historical-rows").children.length,4);
  for(const arm of Object.keys(data.labels)){
   set("arm",arm);
   for(const repr of["native","centerline"]){
    set("representation",repr);
    for(const view of["overlay","difference","prediction","truth"]){
     set("view",view);await tick();await tick();
     assert(el("viewer-title").textContent.includes(data.labels[arm]));
     assert(el("viewer-status").textContent.startsWith("Embedded actual inference"));
     if(arm.startsWith("hawp_"))assert(el("case-metrics").textContent.includes("Wall IoU: N/A"));
     scenes++;
    }
   }
  }
  for(const option of Array.from(el("case").options)){set("case",option.value);await tick();assert(el("viewer-title").textContent.includes(option.value));}
 }
 set("cohort","fixedTest20");await tick();el("common-rows").querySelector('tr[data-arm="cnn_trained"]').click();await tick();
 assert.equal(el("arm").value,"cnn_trained");
 el("opacity").value=".35";el("opacity").dispatchEvent(new dom.window.Event("input"));await tick();
 assert.equal(dom.window.getComputedStyle(doc.querySelector("aside")).overflowY,"auto");
 assert.equal(errors.length,0,errors.join("\n"));
 console.log(JSON.stringify({checkedAtUtc:new Date().toISOString(),caseCount:23,modelCount:11,
  controlScenes:scenes,cohorts:2,externalRuntimeResources:0,passed:true,
  scope:"JSDOM control contract; image events and canvas explicitly mocked. Actual browser rendering is recorded separately."},null,2));
 dom.window.close();
})().catch(error=>{console.error(error);process.exitCode=1;dom.window.close();});
