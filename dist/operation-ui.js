/* User-reviewed door operation, furniture frontage and floorplan-method UI. */
"use strict";
function fitPlannerSettings(){
  if(typeof window==="undefined")return;
  const sidebar=document.querySelector(".planner-sidebar");if(!sidebar?.getBoundingClientRect)return;
  sidebar.style.maxHeight=window.innerWidth>700?`${Math.max(140,window.innerHeight-Math.max(16,sidebar.getBoundingClientRect().top)-16)}px`:"";
}
function operationDoor(){return (floorState.plan?.doors||[]).find(d=>d.id===element("operation-door")?.value);}
function operationUI(){
  const sidebar=document.querySelector(".planner-sidebar");sidebar.tabIndex=0;sidebar.setAttribute("aria-label","Room and furniture settings; scroll independently on wide screens");
  const tools=createNode("section","sidebar-section operation-tools");
  tools.innerHTML=`<h2>Door operation</h2><p class="input-help">Door masks do not predict hinges. Review a door, then mark its hinge and closed leaf tip on the plan.</p><label>Door to review<select id="operation-door"></select></label><label>Opening sweep (degrees)<input id="operation-sweep" type="number" min="-180" max="180" step="5" value="-90"></label><p class="input-help">Positive is clockwise on the image; negative is anticlockwise. Supported magnitude: 5–180 degrees.</p><div class="dimension-fields"><label>Reserve margin (m)<input id="operation-margin" type="number" min="0" max=".3" step=".01" value=".05"></label><label>Leaf thickness (m)<input id="operation-thickness" type="number" min=".01" max=".15" step=".01" value=".04"></label></div><button id="operation-mark" class="button button-outline button-full">Mark hinge, then closed tip</button><button id="operation-apply" class="text-button">Apply swing dimensions</button><button id="operation-remove" class="text-button">Remove reviewed swing</button><p id="operation-door-status" class="input-help" role="status"></p><label>Entrance / route reference<select id="operation-entry"><option value="">Unspecified — geometric reference only</option></select></label><p class="input-help">Select a reviewed physical entrance when known. The model does not identify it.</p><label><input id="show-operation-overlays" type="checkbox" checked> Show swing and front-use areas</label>`;
  sidebar.append(tools);
  const front=createNode("div","operation-front-fields");front.innerHTML=`<h3>Front-use space</h3><label><input id="item-use-front" type="checkbox"> Require access at this front</label><label>Front edge before rotation<select id="item-front-side"><option value="bottom">Bottom edge (+Y)</option><option value="top">Top edge (-Y)</option><option value="left">Left edge (-X)</option><option value="right">Right edge (+X)</option></select></label><div class="dimension-fields"><label>Use-space width (m)<input id="item-use-width" type="number" min=".3" max="5" step=".1" value=".7"></label><label>Use-space depth (m)<input id="item-use-depth" type="number" min=".3" max="3" step=".1" value=".7"></label></div><p class="input-help">The marked front rotates with the furniture. Width/depth are user design choices, not validated ergonomic rules. Shared front-use floor is allowed.</p><p id="item-placement-basis" class="input-help"></p>`;
  element("furniture-properties").append(front);
  const layer=createSvgNode("g",{id:"floor-operation-layer","pointer-events":"none"});element("floor-canvas").insertBefore(layer,element("floor-furniture-layer"));
  const description=createNode("details","method-panel");description.innerHTML=`<summary>Floorplan-aware placement method</summary><p id="operation-method-summary" class="input-help"></p><p class="input-help">Semantic room labels and a room–Door approach graph guide room suitability. Long room boundaries and nearby windows generate wall-relative anchors; full-width reference routes guide circulation. Uniform positions remain a fallback. <a href="https://wodoa44-dot.github.io/TermProj_infgi/Framework.html">See the complete model-to-application framework</a>.</p>`;element("optimizer-status").before(description);
  element("operation-door").onchange=refreshDoorControls;
  element("operation-mark").onclick=()=>{if(!operationDoor()||!floorState.pixelsPerMeter)return announce("Choose a door and set a measured scale first.");plannerExtra.drawMode="doorSwing";plannerExtra.first=null;announce("Click the hinge, then the tip of the CLOSED door leaf. The image uses clockwise angles.");};
  element("operation-apply").onclick=()=>{const door=operationDoor();if(!door?.swing?.reviewed)return announce("Mark the hinge and closed tip first.");setReviewedSwing(door,door.swing.hinge,door.swing.closedTip);};
  element("operation-remove").onclick=()=>{const door=operationDoor();if(door){plannerExtra.history.push({kind:"doors",id:door.id,action:"swing",previous:door.swing});delete door.swing;refreshFloor();refreshDoorControls();}};
  element("operation-entry").onchange=e=>{if(floorState.plan){floorState.plan.entryDoorId=e.target.value||null;refreshFloor();}};
  element("show-operation-overlays").onchange=()=>refreshOperationUI();
  for(const id of ["item-use-front","item-front-side","item-use-width","item-use-depth"])element(id).onchange=()=>{
    const item=selectedFurniture();if(!item)return;
    const usage={enabled:element("item-use-front").checked,frontSide:element("item-front-side").value,widthM:Number(element("item-use-width").value),depthM:Number(element("item-use-depth").value)};
    const error=UsageGeometry.frontError({...item,usage});if(error){announce(error);refreshOperationUI();return;}
    item.usage=usage;refreshFloor();
  };
  window.addEventListener("resize",fitPlannerSettings);window.addEventListener("scroll",fitPlannerSettings,{passive:true});
  refreshOperationUI();fitPlannerSettings();
}
function refreshDoorControls(){
  const door=operationDoor(),swing=door?.swing;
  if(swing?.reviewed){element("operation-sweep").value=swing.sweepDeg;element("operation-margin").value=swing.marginM;element("operation-thickness").value=swing.thicknessM;}
  const geometry=door&&floorState.pixelsPerMeter?UsageGeometry.doorGeometry(door,floorState.pixelsPerMeter):null;
  setStatus("operation-door-status",geometry?.error||geometry?geometry.error||`Reviewed leaf ${geometry.radiusM.toFixed(2)}m; sweep ${swing.sweepDeg}°. Check the displayed movement area.`:door?"Swing is unreviewed; door-mask clearance still applies.":"No door regions. Add a door-clearance correction first.");
}
function setReviewedSwing(door,hinge,closedTip){
  const candidate={...door,swing:{reviewed:true,hinge:[...hinge],closedTip:[...closedTip],sweepDeg:Number(element("operation-sweep").value),marginM:Number(element("operation-margin").value),thicknessM:Number(element("operation-thickness").value),source:"User marked hinge and closed tip; user-selected operation dimensions"}};
  const geometry=UsageGeometry.doorGeometry(candidate,floorState.pixelsPerMeter);if(!geometry||geometry.error)return announce(geometry?.error||"Invalid door operation.");
  plannerExtra.history.push({kind:"doors",id:door.id,action:"swing",previous:door.swing});door.swing=candidate.swing;plannerExtra.drawMode=null;plannerExtra.first=null;refreshFloor();refreshDoorControls();announce("Reviewed swing saved. Check the highlighted area and placement warnings.");
}
function operationDoorPoint(point){
  const door=operationDoor();if(!door)return announce("Choose a door first.");
  if(!plannerExtra.first){plannerExtra.first=[point.x,point.y];announce("Now click the tip of the CLOSED door leaf.");return;}
  setReviewedSwing(door,plannerExtra.first,[point.x,point.y]);
}
function refreshOperationUI(){
  if(!element("operation-door"))return;
  const plan=floorState.plan,select=element("operation-door"),previous=select.value;
  if(plan?.entryDoorId&&!(plan.doors||[]).some(door=>door.id===plan.entryDoorId))plan.entryDoorId=null;select.replaceChildren();
  (plan?.doors||[]).forEach((door,index)=>select.append(new Option(`Door ${index+1} (${door.id})${door.swing?.reviewed?" — reviewed":""}`,door.id)));if((plan?.doors||[]).some(d=>d.id===previous))select.value=previous;
  const entry=element("operation-entry");entry.replaceChildren(new Option("Unspecified — geometric reference only",""));(plan?.doors||[]).forEach((door,i)=>entry.append(new Option(`Door ${i+1} (${door.id})`,door.id)));entry.value=plan?.entryDoorId||"";
  const item=selectedFurniture(),use=item?.usage||{enabled:false,frontSide:"bottom",widthM:Math.max(.7,item?.widthM||.7),depthM:.7};
  element("item-use-front").checked=use.enabled===true;element("item-front-side").value=use.frontSide;element("item-use-width").value=use.widthM;element("item-use-depth").value=use.depthM;
  setStatus("item-placement-basis",item?.placementBasis||"Manual placement; architectural anchor provenance is shown after optimization.");
  const layer=element("floor-operation-layer");layer.replaceChildren();
  const ppm=floorState.pixelsPerMeter;
  if(plan&&ppm&&element("show-operation-overlays").checked){
    const draw=(shape,fill,stroke,label)=>{const polygon=createSvgNode("polygon",{points:shape.polygon.map(p=>p.join(",")).join(" "),fill,stroke,"stroke-width":1.5,"vector-effect":"non-scaling-stroke"});const title=createSvgNode("title");title.textContent=label;polygon.append(title);layer.append(polygon);};
    for(const door of plan.doors||[]){const geometry=UsageGeometry.doorGeometry(door,ppm);if(geometry&&!geometry.error){draw(geometry.reserve,"#dfad5033","#b68126",`Reviewed swing: ${door.id}`);draw(geometry.leaf,"#92572b","#704523",`Open leaf: ${door.id}`);layer.append(createSvgNode("circle",{cx:geometry.hinge[0],cy:geometry.hinge[1],r:3,fill:"#704523"}));}}
    for(const furniture of floorState.furniture){const front=UsageGeometry.frontZone(furniture,ppm);if(front){draw(front,"#488fce22","#397eab",`${furniture.label}: front-use space`);const center=front.polygon.reduce((s,p)=>[s[0]+p[0]/4,s[1]+p[1]/4],[0,0]);layer.append(createSvgNode("line",{x1:furniture.x,y1:furniture.y,x2:center[0],y2:center[1],stroke:"#397eab","stroke-width":2,"vector-effect":"non-scaling-stroke"}));}}
  }
  const graph=plannerExtra.result&&!plannerExtra.stale?plannerExtra.result.planGraph:null;
  setStatus("operation-method-summary",graph?`${graph.roomNodes.length} semantic room nodes; ${graph.connections.length} full-width Door-approach links. ${graph.entryStatus}. Candidate mode: ${plannerExtra.result.candidateMode}.` : "Generate arrangements to inspect this plan's semantic room–Door graph and architectural placement anchors.");
  refreshDoorControls();fitPlannerSettings();
}
function renderOperation3D(project,path){
  if(!floorState.plan||!floorState.pixelsPerMeter)return;
  for(const door of floorState.plan.doors||[]){const geometry=UsageGeometry.doorGeometry(door,floorState.pixelsPerMeter);if(geometry&&!geometry.error)path(geometry.reserve.polygon.map(p=>project(p,1)),"#dfad5033","#b68126");}
  for(const item of floorState.furniture){const front=UsageGeometry.frontZone(item,floorState.pixelsPerMeter);if(front)path(front.polygon.map(p=>project(p,1)),"#488fce22","#397eab");}
}
operationUI();
