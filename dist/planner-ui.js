/* Room optimization, reviewed geometry and an interactive projected 3D scene. */
"use strict";
const plannerExtra={result:null,preview:null,stale:false,resultState:null,drawMode:null,first:null,yaw:.65,pitch:.85,zoom:1,drag:null,revision:0,busy:false};
function extraPlannerUI(){
  element("connect-inference").onclick=async()=>{try{const base=element("inference-address").value.trim().replace(/\/$/,"");if(base&&!/^https?:\/\/[^\s]+$/.test(base))throw Error("Use an http or https service address.");window.FIELDWORK_CONFIG={apiBase:base};const response=await fetch(`${base}/api/health`);if(!response.ok)throw Error("No Room Planner model service was found at this address.");const health=await response.json();const profile=window.ROOM_PLANNER_RELEASE?.modelProfile,learned=["learned_joint","adapted"].includes(profile),ready=profile==="adapted"?health.floorplan?.adapted?.status:learned?health.floorplan?.learned?.status:health.floorplan?.final?.status;setStatus("inference-status",ready==="ready"?(learned?"Trained model service is ready for your new image.":"Reference model service is ready for your new image."):"Service connected; prepare the model assets before analyzing new images.");}catch(error){setStatus("inference-status",error.message);}};
  const sidebar=document.querySelector(".planner-sidebar"),tools=createNode("section","sidebar-section");
  tools.innerHTML=`<h2>Plan from measurements</h2><p class="input-help">Use a measured rectangle, or correct model geometry. Manual areas are user supplied, not neural predictions.</p><div class="dimension-fields"><label>Room width (m)<input id="room-new-width" type="number" min="1" max="30" value="5" step=".1"></label><label>Room depth (m)<input id="room-new-depth" type="number" min="1" max="30" value="4" step=".1"></label></div><button id="new-measured-room" class="button button-outline button-full">Create measured room</button><label>Draw a correction<select id="geometry-kind"><option value="rooms">Room</option><option value="walls">Wall</option><option value="doors">Door clearance</option><option value="fixtures">Fixed fixture</option><option value="windows">Window</option></select></label><label>Room name<select id="geometry-room-name"><option>Bedroom</option><option>Living room</option><option>Kitchen</option><option>Bathroom</option><option>Hallway</option><option>Storage</option><option>Other room</option></select></label><button id="geometry-draw" class="button button-outline button-full">Mark rectangle with two clicks</button><button id="geometry-undo" class="text-button">Undo last correction</button><button id="geometry-clear" class="text-button">Clear all detected geometry</button>`;
  sidebar.append(tools);
  const properties=element("furniture-properties"),extra=createNode("div");
  extra.innerHTML=`<label>Assign to room<select id="item-room"><option value="">Any detected room</option></select></label><label>Placement preference<select id="item-preference"><option value="">No preference</option><option>near window</option><option>against wall</option><option>centered</option></select></label><label class="furniture-lock-control"><input id="item-locked" type="checkbox"> Lock position and rotation</label><p id="item-lock-help" class="input-help">A locked item stays in place during automatic arrangement. Unlock it before dragging, nudging or rotating. Dimensions remain editable.</p><label><input id="item-rotation" type="checkbox" checked> Allow rotation and wall alignment</label><label>Copies to add<input id="item-copies" type="number" min="1" max="12" value="1"></label><button id="item-duplicate" class="text-button">Add copies of selected item</button><p class="input-help">New copies are unlocked so they can be arranged separately.</p>`;
  properties.append(extra);
  const panel=createNode("section","panel optimization-panel");
  panel.innerHTML=`<div class="panel-heading"><h2>Automatic arrangement</h2><span class="status-pill">Runs in your browser</span></div><p>Choose furniture, review the wall and door regions, and set your measured scale. Compare arrangements checked against the supplied geometry and a walking grid. Missing or unrecognized obstacles need manual correction.</p><label for="planner-requirements">Requirements (supported English phrases)</label><textarea id="planner-requirements" rows="2" placeholder="desk near window; bed in bedroom; keep 0.6 m walkway"></textarea><p class="input-help">Grammar: TYPE in ROOM; TYPE near window / against wall / centered; keep NUMBER m walkway. Unsupported text is reported. This parser is not a VLM or LLM.</p><div class="heading-actions"><label>Walking width (m)<input id="walkway-width" type="number" min=".3" max="2" step=".1" value=".5"></label><button id="run-optimizer" class="button button-primary">Generate arrangements</button><button id="planner-show-3d" class="button button-outline">Toggle 3D view</button><label><input id="planner-show-routes" type="checkbox" checked> Show walking routes</label></div><p id="optimizer-status" role="status">Add the furniture you want to arrange. Invalid manual edits stay visible with warnings.</p><div id="layout-alternatives" class="layout-alternatives"></div><div id="unplaced-items"></div><canvas id="planner-3d" width="1000" height="600" hidden aria-label="Interactive 3D room view; drag to orbit and scroll to zoom"></canvas><p id="three-help" class="input-help" hidden>Drag to orbit; scroll to zoom. Furniture heights are illustrative defaults. No ceiling, photorealism or inferred structural height.</p><div class="heading-actions"><label class="button button-outline" for="layout-import">Restore exported JSON</label><input id="layout-import" type="file" accept="application/json" hidden><button id="export-overlay" class="button button-outline">Export 2D SVG</button></div>`;
  document.querySelector(".canvas-column").append(panel);
  const walkSummary=createNode("p","input-help","Routes are relative to reviewed geometry and your measured scale.");walkSummary.id="walkway-summary";element("optimizer-status").after(walkSummary);
  const checkSummary=createNode("div","input-help");checkSummary.id="planner-validation-summary";checkSummary.setAttribute("aria-live","polite");walkSummary.after(checkSummary);
  const routes=createSvgNode("g",{id:"floor-route-layer","pointer-events":"none"});element("floor-canvas").insertBefore(routes,element("floor-furniture-layer"));
  element("new-measured-room").onclick=async()=>{
    const w=Number(element("room-new-width").value),d=Number(element("room-new-depth").value);if(!(w>=1&&w<=30&&d>=1&&d<=30))return announce("Room dimensions must be 1–30 m.");
    const ppm=100,margin=20,width=w*ppm+40,height=d*ppm+40,svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="white"/><rect x="20" y="20" width="${w*ppm}" height="${d*ppm}" fill="#f4f8fc" stroke="#263e50" stroke-width="5"/></svg>`;
    await loadFloorPlan({id:"measured-room",name:`Measured ${w} × ${d} m room`,image:`data:image/svg+xml;base64,${btoa(svg)}`,imageSize:{width,height},rooms:[{id:"manual-room",name:"Living room",polygon:[[margin,margin],[width-margin,margin],[width-margin,height-margin],[margin,height-margin]]}],doors:[],walls:[],fixtures:[],windows:[],pixelsPerMeter:ppm,geometrySource:"User supplied measured rectangle"},"manual");
    announce("Measured room created. Mark door clearance, windows and fixtures before optimization.");updateExtraPlanner();
  };
  element("geometry-draw").onclick=()=>{if(!floorState.plan)return announce("Choose a plan first.");plannerExtra.drawMode=element("geometry-kind").value;plannerExtra.first=null;announce("Click two opposite corners of the correction rectangle. Escape cancels.");};
  element("floor-canvas").addEventListener("pointerdown",event=>{
    if(!plannerExtra.drawMode)return;event.stopImmediatePropagation();event.preventDefault();const p=canvasPoint(event);
    if(plannerExtra.drawMode==="doorSwing"){operationDoorPoint(p);return;}
    if(!plannerExtra.first){plannerExtra.first=[p.x,p.y];announce("Click the opposite corner.");return;}
    const [x,y]=plannerExtra.first,x0=Math.min(x,p.x),y0=Math.min(y,p.y),x1=Math.max(x,p.x),y1=Math.max(y,p.y),kind=plannerExtra.drawMode;
    if(x1-x0<3||y1-y0<3)return announce("Choose a larger rectangle.");
    const feature={id:`manual-${Date.now()}`,name:kind==="rooms"?element("geometry-room-name").value:kind,polygon:[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],manual:true};
    (floorState.plan[kind]??=[]).push(feature);plannerExtra.history??=[];plannerExtra.history.push({kind,id:feature.id});plannerExtra.drawMode=null;plannerExtra.first=null;floorState.plan.manualGeometryEdits=true;floorState.plan.geometrySource=floorState.plan.mode==="manual"?"User-supplied geometry and manual corrections":"Model geometry with user corrections";renderFloorGeometry();refreshFloor();announce("Correction added. Hard constraints use the updated geometry.");
  },true);
  element("geometry-undo").onclick=()=>{const h=plannerExtra.history?.pop();if(h&&floorState.plan){if(h.action==="swing"){const door=floorState.plan.doors.find(d=>d.id===h.id);if(door){if(h.previous)door.swing=h.previous;else delete door.swing;}}else floorState.plan[h.kind]=floorState.plan[h.kind].filter(f=>f.id!==h.id);renderFloorGeometry();refreshFloor();}};
  element("geometry-clear").onclick=()=>{if(!floorState.plan)return;["rooms","walls","doors","fixtures","windows"].forEach(k=>floorState.plan[k]=[]);delete floorState.plan.entryDoorId;floorState.plan.detectionCleared=true;floorState.plan.manualGeometryEdits=true;floorState.plan.geometrySource="User cleared model geometry";plannerExtra.history=[];renderFloorGeometry();refreshFloor();announce("Geometry cleared. Draw measured usable rooms and obstacles.");};
  element("item-room").onchange=e=>{const i=selectedFurniture();if(i){i.roomId=e.target.value;refreshFloor();}};
  element("item-preference").onchange=e=>{const i=selectedFurniture();if(i){i.preference=e.target.value;refreshFloor();}};
  element("item-rotation").onchange=e=>{const i=selectedFurniture();if(i){i.allowRotation=e.target.checked;refreshFloor();}};
  element("item-locked").onchange=e=>{const i=selectedFurniture();if(i){i.locked=e.target.checked;floorState.drag=null;refreshFloor();announce(i.locked?"Position and rotation locked. Automatic arrangement will keep this item here.":"Item unlocked. It can be moved, rotated and arranged again.");}};
  element("item-duplicate").onclick=()=>{const i=selectedFurniture(),n=Number(element("item-copies").value);if(!i||!Number.isInteger(n)||n<1||n>12)return;for(let k=0;k<n;k++)floorState.furniture.push({...i,id:`copy-${Date.now()}-${k}`,locked:false});refreshFloor();};
  element("run-optimizer").onclick=runAutomaticPlanner;
  element("planner-requirements").oninput=()=>invalidatePlannerResults("Requirements changed. Generate arrangements again to update the results.");
  element("walkway-width").onchange=()=>refreshFloor();
  element("planner-show-routes").onchange=()=>updateExtraPlanner();
  element("planner-show-3d").onclick=()=>{element("planner-3d").hidden=!element("planner-3d").hidden;element("three-help").hidden=element("planner-3d").hidden;renderPlanner3D();};
  element("layout-import").onchange=async e=>{try{const f=e.target.files[0];if(!f||f.size>10*1024*1024)throw Error("Use a JSON layout below 10 MiB.");const r=JSON.parse(await f.text());validateImportedLayout(r);await loadFloorPlan(r.plan,r.plan.mode||"manual");floorState.furniture=r.furniture;restoreOptimizationRecord(r);refreshFloor();announce("Layout restored. Review placement checks.");}catch(err){announce(err.message);}};
  element("export-overlay").onclick=async()=>{try{const clone=element("floor-canvas").cloneNode(true);clone.querySelector("#floor-suggestion-layer")?.remove();clone.setAttribute("xmlns",SVG_NAMESPACE);const image=clone.querySelector("#floor-base-image"),source=image?.getAttribute("href");if(source&&!source.startsWith("data:")){const photo=await new Promise((resolve,reject)=>{const i=new Image();i.onload=()=>resolve(i);i.onerror=reject;i.src=source;}),canvas=document.createElement("canvas");canvas.width=photo.naturalWidth;canvas.height=photo.naturalHeight;canvas.getContext("2d").drawImage(photo,0,0);image.setAttribute("href",canvas.toDataURL("image/png"));}downloadArtifact(new XMLSerializer().serializeToString(clone),"room-layout.svg","image/svg+xml");}catch{announce("The original plan image could not be embedded. Export JSON or choose the original image again.");}};
  const canvas=element("planner-3d");canvas.onpointerdown=e=>{plannerExtra.drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);};canvas.onpointermove=e=>{if(!plannerExtra.drag)return;plannerExtra.yaw+=(e.clientX-plannerExtra.drag.x)*.01;plannerExtra.pitch=Math.max(.2,Math.min(1.45,plannerExtra.pitch+(e.clientY-plannerExtra.drag.y)*.005));plannerExtra.drag={x:e.clientX,y:e.clientY};renderPlanner3D();};canvas.onpointerup=()=>plannerExtra.drag=null;canvas.onpointercancel=()=>plannerExtra.drag=null;canvas.onwheel=e=>{e.preventDefault();plannerExtra.zoom=Math.max(.5,Math.min(2,plannerExtra.zoom-e.deltaY*.001));renderPlanner3D();};
  document.addEventListener("keydown",e=>{if(e.key==="Escape"){plannerExtra.drawMode=null;plannerExtra.first=null;}});
}
function validateImportedLayout(r){
  if(r?.schemaVersion!==1||!r.plan?.imageSize||!Array.isArray(r.furniture)||r.furniture.length>100)throw Error("Unsupported layout format.");
  const sz=r.plan.imageSize;if(![sz.width,sz.height].every(n=>Number.isFinite(n)&&n>0&&n<=20000))throw Error("Invalid plan dimensions.");
  const image=String(r.plan.image||"");if(!/^(data:image\/(png|jpeg|webp|svg\+xml);base64,|data\/|https?:\/\/)/.test(image))throw Error("Unsupported plan image path.");
  if(!Number.isFinite(r.plan.pixelsPerMeter)||r.plan.pixelsPerMeter<=0)throw Error("The layout needs a finite measured scale.");
  for(const k of ["rooms","walls","doors","fixtures","windows"])for(const f of r.plan[k]||[])if(!Array.isArray(f.polygon)||f.polygon.length>20000||!f.polygon.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)))throw Error("Invalid geometry.");
  if(r.plan.entryDoorId&&!(r.plan.doors||[]).some(door=>door.id===r.plan.entryDoorId))throw Error("The saved entrance reference is missing.");
  for(const i of r.furniture)if(![i.x,i.y,i.widthM,i.depthM,i.rotation||0].every(Number.isFinite)||i.widthM<=0||i.depthM<=0||(i.locked!==undefined&&typeof i.locked!=="boolean"))throw Error("Invalid furniture dimensions, coordinates or lock state.");
  if(typeof UsageGeometry!=="undefined"){
    for(const item of r.furniture){const error=UsageGeometry.frontError(item);if(error)throw Error(error);}
    for(const door of r.plan.doors||[]){const geometry=UsageGeometry.doorGeometry(door,r.plan.pixelsPerMeter);if(geometry?.error)throw Error(geometry.error);}
  }
}
function downloadArtifact(content,name,type){const url=URL.createObjectURL(new Blob([content],{type})),a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function plannerInputFingerprint(){
  const plan=floorState.plan;
  return JSON.stringify({plan:plan?{id:plan.id,imageSize:plan.imageSize,rooms:plan.rooms,walls:plan.walls,doors:plan.doors,fixtures:plan.fixtures,windows:plan.windows,entryDoorId:plan.entryDoorId}:null,scale:floorState.pixelsPerMeter,furniture:floorState.furniture,requirements:element("planner-requirements")?.value||"",walkwayM:Number(element("walkway-width")?.value)||.5});
}
function invalidatePlannerResults(message="The plan, scale or furniture changed. Generate arrangements again to update the results."){
  plannerExtra.preview=null;
  if(typeof renderSuggestionPreview==="function")renderSuggestionPreview();
  if(!plannerExtra.result||plannerExtra.stale)return;
  plannerExtra.stale=true;plannerExtra.active=null;showAlternatives(plannerExtra.result);setStatus("optimizer-status",message);
}
function lockedAlternativeError(items){
  if(!Array.isArray(items))return "This arrangement has no valid furniture list.";
  for(const current of floorState.furniture.filter(i=>i.locked===true)){
    const proposed=items.find(i=>i.id===current.id);
    if(!proposed||["x","y","widthM","depthM"].some(k=>proposed[k]!==current[k])||(proposed.rotation||0)!==(current.rotation||0))return `${current.label||"Furniture"} is locked. This arrangement would move, rotate, resize or remove it. Generate again or unlock it first.`;
  }
  return null;
}
async function runAutomaticPlanner(){
  if(!floorState.plan||!floorState.pixelsPerMeter)return announce("Choose a plan and set your measured scale first.");
  if(!floorState.furniture.length)return announce("Add at least one furniture item first.");
  const button=element("run-optimizer");plannerExtra.busy=true;button.disabled=true;setStatus("optimizer-status","Searching positions and validating walking access…");await new Promise(r=>setTimeout(r,30));
  try{
    plannerExtra.requests=floorState.furniture.map(i=>({...i}));
    const started=performance.now();plannerExtra.result=LayoutOptimizer.optimize(floorState.plan,floorState.furniture,floorState.pixelsPerMeter,{requirements:element("planner-requirements").value,walkwayM:plannerWalkwayM(),seed:2039+(plannerExtra.revision++),restarts:18});
    plannerExtra.stale=false;plannerExtra.resultState=plannerInputFingerprint();
    const result=plannerExtra.result,unsupported=result.parsed?.unsupported||[];showAlternatives(result);
    setStatus("optimizer-status",`${result.alternatives.length} candidate layouts in ${((performance.now()-started)/1000).toFixed(2)} s. ${result.explanation}${result.blockedByLockedItems?" Locked items were kept in place. Correct the conflicts or unlock those items before generating again.":""}${unsupported.length?` Unsupported: ${unsupported.join("; ")}.`:""}`);
    plannerExtra.preview=null;plannerExtra.active=null;
    if(result.alternatives.length){setStatus("optimizer-status",element("optimizer-status").textContent+" Preview a suggestion, then apply it. Your current furniture has not moved.");}else renderUnplaced(result.unplaced);
    if(typeof refreshExperienceUI==="function")refreshExperienceUI();
  }catch(err){setStatus("optimizer-status",err.message);}finally{plannerExtra.busy=false;button.disabled=false;if(typeof refreshExperienceUI==="function")refreshExperienceUI();}
}
function plannerPercent(value){return Number.isFinite(value)?`${(value*100).toFixed(1)}%`:"n/a";}
function plannerMeters(value){return Number.isFinite(value)?`${value.toFixed(2)} m`:"n/a";}
function plannerWalkwayM(){
  const parsed=LayoutOptimizer.parseRequirements(element("planner-requirements")?.value||"");
  return parsed.rules.find(rule=>rule.walkwayM)?.walkwayM||Number(element("walkway-width")?.value)||.5;
}
function plannerNavigationText(nav){
  if(!nav)return "Walking metrics are unavailable for this saved layout.";
  if(!Number.isFinite(nav.quality))return `Legacy connectivity ${plannerPercent(nav.connectivity)}. This older metric is not circulation quality; generate again for current walking metrics.`;
  const certification=nav.accessCertification;
  const finalAccess=certification?` Final furniture access ${certification.passed?"passed":"requires review"} on ${plannerMeters(certification.actualGridStepM)} grid; ${certification.frontRequests?`${certification.frontRequests} configured front-use target(s)`:"any reachable side"}.`:" Final finer-grid furniture access is not recorded for this result; generate again.";
  return `Circulation quality ${plannerPercent(nav.quality)} · door approach ${plannerPercent(nav.doorApproachCoverage)} · door route efficiency ${plannerPercent(nav.doorRouteEfficiency)} · walkable area retained ${plannerPercent(nav.walkableRetention)} · mean furniture access ${plannerMeters(nav.meanAccessDistanceM)}.${!Number.isFinite(nav.doorRouteEfficiency)?" No door routes evaluated.":""}${nav.unavailableDoorCount>0?` ${nav.unavailableDoorCount} marked door(s) have no evaluable approach ports.`:""}${finalAccess}`;
}
function plannerMissingGeometry(){
  const missing=[];
  if(!floorState.plan?.walls?.length)missing.push("No wall regions: wall intersections not evaluated.");
  if(!floorState.plan?.doors?.length)missing.push("No door regions: door clearance and door routes not evaluated.");
  return missing.join(" ");
}
function showAlternatives(result){
  const container=element("layout-alternatives");container.replaceChildren();
  if(result&&plannerExtra.stale){container.append(createNode("p","stale-layout-note","Previous arrangements were invalidated by your changes. Generate again to compare current scores and layouts."));return;}
  (result?.alternatives||[]).forEach((a,index)=>{
    const card=createNode("div","layout-option"+(plannerExtra.active===a?" is-applied":plannerExtra.preview===a?" is-previewing":"")),items=a.items||[],unplaced=a.unplaced||[],components=a.components||{},total=plannerExtra.requests?.length||items.length+unplaced.length;
    const name=typeof suggestionName==="function"?suggestionName(a):({space:"Request completion",circulation:"Circulation",balance:"Balance"}[a.objective]||"Arrangement");
    card.append(createNode("h3","",`${index+1}. ${name}`),createNode("p","",`${items.length} / ${total} requested items placed · ${unplaced.length} unplaced · search score ${Number.isFinite(a.score)?a.score.toFixed(1):"n/a"}/100`));
    const modern=Number.isFinite(a.navigation?.quality);
    card.append(createNode("p","suggestion-key-score",`Walking score ${plannerPercent(modern?a.navigation.quality:components.circulation)}`));
    const explanation=createNode("details","suggestion-score-details");explanation.append(createNode("summary","","Why this suggestion?"));
    explanation.append(createNode("p","input-help",`Request completion ${plannerPercent(components.placement)} · ${modern?"Circulation quality":"Legacy connectivity"} ${plannerPercent(modern?a.navigation.quality:components.circulation)} · balance ${plannerPercent(components.balance)} · preference ${plannerPercent(components.preference)}`));
    explanation.append(createNode("p","input-help",plannerNavigationText(a.navigation)),createNode("p","input-help",`Walking width ${plannerMeters(a.navigation?.walkwayM??result.walkwayM)} · grid ${plannerMeters(a.navigation?.gridStepM)}. Scores are explicit search preferences, not learned quality.`));
    card.append(explanation);
    const missing=plannerMissingGeometry();if(missing)card.append(createNode("p","input-help",missing));
    if(unplaced.length){const details=createNode("details"),summary=createNode("summary","",`Unplaced requests (${unplaced.length})`);details.append(summary);unplaced.forEach(item=>details.append(createNode("p","",`${item.label||item.id}: ${item.reason||"No placement found within this search budget."}`)));card.append(details);}
    const actions=createNode("div","suggestion-actions"),preview=createNode("button","button button-outline","Preview layout");preview.onclick=()=>previewAlternative(a);
    const apply=createNode("button","button button-primary",plannerExtra.active===a?"Applied":"Apply to my layout");apply.disabled=plannerExtra.active===a;apply.onclick=()=>applyAlternative(a);actions.append(preview,apply);card.append(actions);container.append(card);
  });
}
function resetExtraPlanner(){plannerExtra.preview=null;plannerExtra.result=null;plannerExtra.stale=false;plannerExtra.resultState=null;plannerExtra.active=null;plannerExtra.requests=[];plannerExtra.history=[];plannerExtra.drawMode=null;plannerExtra.first=null;showAlternatives(null);renderUnplaced([]);setStatus("optimizer-status","Add furniture and generate arrangements for this plan.");}
function restoreOptimizationRecord(record){plannerExtra.preview=null;const saved=record.optimization;plannerExtra.active=null;plannerExtra.result=saved?.result||null;plannerExtra.stale=saved?.stale===true;plannerExtra.requests=Array.isArray(saved?.requests)?saved.requests:[];if(saved){element("planner-requirements").value=String(saved.requirements||"");element("walkway-width").value=Number(saved.walkwayM)||.5;setStatus("optimizer-status",plannerExtra.stale?"Restored furniture and lock states. Previous arrangements are stale; generate again to update them.":"Restored generated alternatives and scores; current furniture and lock states are checked again against the saved geometry.");}plannerExtra.resultState=plannerInputFingerprint();showAlternatives(plannerExtra.result);renderUnplaced(plannerExtra.result?.unplaced||[]);}
function previewAlternative(alternative){
  if(plannerExtra.resultState&&plannerExtra.resultState!==plannerInputFingerprint())invalidatePlannerResults();
  if(plannerExtra.stale)return announce("Your inputs changed. Generate new suggestions before previewing.");
  const lockError=lockedAlternativeError(alternative?.items);if(lockError)return announce(lockError);
  const check=LayoutOptimizer.validate(floorState.plan,alternative.items,floorState.pixelsPerMeter,{walkwayM:plannerWalkwayM()});
  if(!check.valid)return announce("This suggestion no longer fits your current settings. Generate again.");
  plannerExtra.preview=alternative;
  showAlternatives(plannerExtra.result);
  if(typeof refreshExperienceUI==="function")refreshExperienceUI();
  element("floor-canvas-container").scrollIntoView?.({behavior:"smooth",block:"center"});
}
function applyAlternative(a){
  if(plannerExtra.resultState&&plannerExtra.resultState!==plannerInputFingerprint())invalidatePlannerResults();
  if(plannerExtra.stale)return announce("The inputs changed. Generate arrangements again before applying a result.");
  const lockError=lockedAlternativeError(a?.items);if(lockError){invalidatePlannerResults(lockError);return announce(lockError);}
  const items=a.items.map(i=>{const current=floorState.furniture.find(f=>f.id===i.id);return {...i,locked:current?current.locked===true:i.locked===true};});
  const checked=LayoutOptimizer.validate(floorState.plan,items,floorState.pixelsPerMeter,{walkwayM:plannerWalkwayM()});
  if(!checked.valid){invalidatePlannerResults("This arrangement no longer fits the current plan or walking clearance. Generate again.");return announce("This arrangement no longer fits the current plan or walking clearance. Generate again.");}
  floorState.furniture=items;floorState.selectedId=null;plannerExtra.preview=null;plannerExtra.active=a;plannerExtra.resultState=plannerInputFingerprint();renderUnplaced(a.unplaced);refreshFloor();showAlternatives(plannerExtra.result);announce("Suggestion applied. You can edit or lock any furniture item.");
}
function renderUnplaced(items){const box=element("unplaced-items");box.replaceChildren();if(items.length){box.append(createNode("h3","","Unplaced requests"));items.forEach(i=>box.append(createNode("p","",`${i.label}: ${i.reason}`)));const retry=createNode("button","text-button","Restore unplaced furniture for editing");retry.onclick=()=>{const input=plannerExtra.requests||[];items.forEach(i=>{const original=input.find(x=>x.id===i.id);if(original&&!floorState.furniture.some(x=>x.id===i.id))floorState.furniture.push({...original});});refreshFloor();};box.append(retry);}}
function updateExtraPlanner(){
  if(!element("item-room"))return;
  if(typeof refreshOperationUI==="function")refreshOperationUI();
  const item=selectedFurniture(),sel=element("item-room");sel.replaceChildren(new Option("Any detected room",""));(floorState.plan?.rooms||[]).forEach(r=>sel.append(new Option(`${r.name||r.id} (${r.id})`,r.id)));sel.value=item?.roomId||"";element("item-preference").value=item?.preference||"";element("item-rotation").checked=item?.allowRotation!==false;element("item-rotation").disabled=item?.locked===true;element("item-locked").checked=item?.locked===true;
  const layer=element("floor-route-layer");layer.replaceChildren();
  const summary=element("planner-validation-summary");summary?.replaceChildren();
  if(plannerExtra.result&&!plannerExtra.stale&&plannerExtra.resultState&&plannerExtra.resultState!==plannerInputFingerprint())invalidatePlannerResults();
  if(floorState.drag){setStatus("walkway-summary","Release the furniture to check walking clearance.");return;}
  if(floorState.plan&&floorState.pixelsPerMeter&&floorState.furniture.length){
    const check=LayoutOptimizer.validate(floorState.plan,floorState.furniture,floorState.pixelsPerMeter,{walkwayM:plannerWalkwayM()});
    const nav=check.navigation;
    setStatus("walkway-summary",nav?`${plannerMeters(nav.walkwayM)} walking width · ${plannerMeters(nav.gridStepM)} grid · ${(nav.routes||[]).length} evaluated routes. ${plannerNavigationText(nav)}`:"Walking access not evaluated until footprint conflicts are corrected.");
    if(summary){
      const footprintsPass=check.footprintsValid??(!!nav||check.valid),walkingPass=nav&&!nav.errors?.length;
      summary.append(createNode("span",`status-pill ${footprintsPass?"ready":"warning"}`,`Footprints: ${footprintsPass?"no conflicts in supplied geometry":"review required"}`),document.createTextNode(" "),createNode("span",`status-pill ${nav?(walkingPass?"ready":"warning"):""}`,`Walking access: ${nav?(walkingPass?"evaluated checks passed":"review required"):"not evaluated"}`));
      const missing=plannerMissingGeometry();if(missing)summary.append(createNode("p","",missing));
      summary.append(createNode("p","",`Configured front-use areas must be clear and reachable. Unconfigured requests may use any reachable side. Reviewed swings: ${check.operation?.doorsChecked??nav?.operation?.doorsChecked??0}; unreviewed doors: ${check.operation?.unreviewedDoors??nav?.operation?.unreviewedDoors??floorState.plan.doors?.length??0}. Unknown swing directions are not certified. Finite grid checks are not a physical accessibility certification.`));
      if(nav?.routeDetails?.length){const details=createNode("details"),heading=createNode("summary","",`Walking route targets (${nav.routeDetails.length})`);details.append(heading);nav.routeDetails.forEach((route,index)=>details.append(createNode("p","",`${index+1}. ${route.label||route.targetId||route.kind||"Access target"}: ${plannerMeters(route.distanceM)}${Number.isFinite(route.baselineDistanceM)?` · empty-plan reference ${plannerMeters(route.baselineDistanceM)}`:""}`)));summary.append(details);}
    }
    if(nav&&element("planner-show-routes").checked)(nav.routes||[]).forEach((route,index)=>{if(route.length>1){const detail=nav.routeDetails?.[index],label=detail?`${detail.label||detail.targetId||detail.kind||"Access target"}: ${plannerMeters(detail.distanceM)}`:`Walking route ${index+1}; legacy target metadata unavailable`,path=createSvgNode("polyline",{points:route.map(p=>p.join(",")).join(" "),fill:"none",stroke:"#168b76","stroke-width":3,"stroke-dasharray":"6 4","vector-effect":"non-scaling-stroke",role:"img","aria-label":label});const title=createSvgNode("title");title.textContent=label;path.append(title);layer.append(path);}});
    if(!check.valid){const warnings=element("floor-warnings");check.errors.slice(0,8).forEach(error=>warnings.append(createNode("p","constraint-warning",`${check.operation?.errors.length?"Operation":nav?"Walking":"Footprint"} check: ${error}`)));}
  }else setStatus("walkway-summary",floorState.plan?"Add furniture and set a measured scale to evaluate walking access.":"Choose a plan and a measured scale to evaluate walking access.");
  renderPlanner3D();
}
function renderPlanner3D(){
  const canvas=element("planner-3d");if(!canvas||canvas.hidden||!floorState.plan)return;
  const ctx=canvas.getContext("2d"),{width,height}=floorState.plan.imageSize,ppm=floorState.pixelsPerMeter||100,scale=Math.min(760/width,400/height)*plannerExtra.zoom,yaw=plannerExtra.yaw,pitch=plannerExtra.pitch;
  const project=(p,z=0)=>{const x=p[0]-width/2,y=p[1]-height/2,a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw);return [500+a*scale,330+b*Math.sin(pitch)*scale-z*Math.cos(pitch)*scale];};
  const path=(points,fill,stroke="#375468")=>{ctx.beginPath();points.forEach((p,k)=>k?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke();};
  ctx.fillStyle="#f0f6fc";ctx.fillRect(0,0,1000,600);
  (floorState.plan.rooms||[]).forEach(room=>path(room.polygon.map(p=>project(p)),"#dbe8ef"));
  if(typeof renderOperation3D==="function")renderOperation3D(project,path);
  const solids=[];
  (floorState.plan.walls||[]).forEach(wall=>{const points=wall.polygon;for(let k=0;k<points.length;k++){const a=points[k],b=points[(k+1)%points.length];solids.push({depth:project(a)[1]+project(b)[1],points:[project(a),project(b),project(b,ppm*.8),project(a,ppm*.8)],color:"#bbcad7b0"});}});
  floorState.furniture.forEach(item=>{const corners=LayoutOptimizer.corners(item,ppm),h=ppm*({wardrobe:1.9,bed:.5,desk:.75,table:.75,chair:.8,sofa:.8,bookshelf:1.7}[item.type]||.8);for(let k=0;k<4;k++){const a=corners[k],b=corners[(k+1)%4];solids.push({depth:project(a)[1]+project(b)[1],points:[project(a),project(b),project(b,h),project(a,h)],color:item.color||"#9fbfd3"});}solids.push({depth:project([item.x,item.y])[1]*2+1,points:corners.map(p=>project(p,h)),color:item.color||"#bad3e4",label:item.label,center:project([item.x,item.y],h)});});
  solids.sort((a,b)=>a.depth-b.depth).forEach(face=>{path(face.points,face.color);if(face.label){ctx.fillStyle="#18384d";ctx.font="15px sans-serif";ctx.textAlign="center";ctx.fillText(face.label,...face.center);}});
  (floorState.plan.doors||[]).forEach(door=>path(door.polygon.map(p=>project(p,1)),"#e3b660"));ctx.fillStyle="#36546b";ctx.font="16px sans-serif";ctx.textAlign="left";ctx.fillText("Interactive 3D geometry • drag to orbit",24,30);
}
extraPlannerUI();
