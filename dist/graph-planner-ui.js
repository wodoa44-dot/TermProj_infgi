/* Refined graph obstacles drive the unchanged search, navigation and usage checks.
 * Embedded results are precomputed; live images use the optional graph service.
 */
"use strict";
const graphPlannerUI={demo:null,labels:{
 current_v2:"Before: existing v2 contour walls",refined_mask:"Control: refined decoder masks only",refined_graph:"After: refined graph constraints"}};
function graphPlanVersion(){return floorState.plan?.graphPlannerVersion||"refined_graph";}
function renderGraphPlannerOverlay(){
 const layer=element("graph-planner-layer");if(!layer)return;layer.replaceChildren();
 const graph=floorState.plan?.wallGraph;if(!graph||!element("graph-show-edges")?.checked)return;
 for(const edge of graph.edges){
  if(!Array.isArray(edge.points)||edge.points.length!==2)continue;
  const [a,b]=edge.points;if(![...a,...b].every(Number.isFinite))continue;
  layer.append(createSvgNode("line",{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:"#d76613","stroke-width":1.8,"vector-effect":"non-scaling-stroke"}));
 }
 for(const node of graph.nodes)if(node.point?.every(Number.isFinite))layer.append(createSvgNode("circle",{cx:node.point[0],cy:node.point[1],r:2.3,fill:"#d76613","vector-effect":"non-scaling-stroke"}));
}
function refreshGraphPlannerUI(){
 const select=element("graph-wall-version");if(!select)return;
 const plan=floorState.plan,versions=plan?.wallGeometryVersions;
 select.disabled=!versions||plan.detectionCleared===true;if(versions)select.value=graphPlanVersion();
 element("graph-load-requests").disabled=!graphPlannerUI.demo?.cases?.some(c=>c.id===plan?.id);
 const graph=plan?.wallGraph,active=graphPlanVersion()==="refined_graph"&&versions&&!plan.detectionCleared;
 if(plan?.graphDemoScale)element("graph-demo-status").textContent="ASSUMED paired-test scale: image width10m. Four requests use0.65m front depth. Replace this assumption with a measured reference for your room.";
 element("graph-active-summary").textContent=versions?(active?
  (graph?.edges.length||0)+" connected model edges feed "+plan.walls.length+" collision-wall regions. Their mask-supported widths enter footprint, front-use and full-width walking checks.":
  graphPlannerUI.labels[graphPlanVersion()]+". "+plan.walls.length+" wall regions are active; refined graph strips are disabled in this comparison."):
  "Use an embedded model plan or the graph model service. Manual geometry remains fully editable.";
 if(plan?.graphPlannerSelection&&!plan.detectionCleared){
  element("detection-name").textContent="CNN + HAWP · refined junction graph";
  element("detection-summary").textContent=graphPlannerUI.labels[graphPlanVersion()]+" · actual predicted wall geometry drives editing and arrangement checks.";
  const link=element("compare-model-link");link.href="RoomPlannerGraphComparison.html";link.textContent="Compare the same layouts";
  const note=element("model-quality-note");note.hidden=false;note.textContent="Review the outline and mark real dimensions and door hinges. This integration uses three known diagnostic plans; recognition scores and layout checks are reported separately.";
 }
 renderGraphPlannerOverlay();if(typeof fitPlannerSettings==="function")fitPlannerSettings();
}
function chooseGraphVersion(version){
 const plan=floorState.plan,value=plan?.wallGeometryVersions?.[version];if(!value)return;
 const manual=plan.walls.filter(w=>w.manual);plan.walls=structuredClone(value.walls).concat(manual);
 plan.wallGraph=structuredClone(value.wallGraph);plan.graphPlannerVersion=version;
 plan.geometrySource=value.geometrySource+(manual.length?" + user wall corrections":"");
 invalidatePlannerResults("Wall source changed. Furniture, scale, reviewed swings and front-use rules were kept. Generate again with the same seed to compare.");
 renderFloorGeometry();refreshFloor();announce("Wall source changed. Your furniture and reviewed operation spaces have been kept.");
}
async function loadGraphDemoRequests(){
 const entry=graphPlannerUI.demo?.cases?.find(c=>c.id===floorState.plan?.id);if(!entry)return;
 if(floorState.furniture.some(i=>i.locked))return announce("Unlock or clear existing furniture before loading the paired test requests.");
 const plan=floorState.plan;floorState.pixelsPerMeter=entry.pixelsPerMeter;plan.pixelsPerMeter=entry.pixelsPerMeter;
 plan.reference=null;floorState.reference=null;plan.graphDemoCalibration={status:"assumed",imageWidthM:10,source:"Paired-test assumption; not a measured building dimension"};
 plan.graphDemoScale=true;plan.scaleStatus="ASSUMED test scale only";
 floorState.furniture=entry.furniture.map((i,index)=>{
  const room=plan.rooms.find(r=>r.id===i.roomId)||plan.rooms[0];
  const center=room.polygon.reduce((sum,p)=>[sum[0]+p[0]/room.polygon.length,sum[1]+p[1]/room.polygon.length],[0,0]);
  return {...structuredClone(i),x:center[0]+index*8,y:center[1]+index*8,color:FURNITURE_PRESETS.find(p=>p.type===i.type)?.color||"#bad3c9"};
 });
 floorState.selectedId=floorState.furniture[0]?.id||null;plannerExtra.revision=0;element("graph-search-seed").value="2039";
 updateScaleStatus();refreshFloor();refreshGraphPlannerUI();
 setStatus("graph-demo-status","Paired setup: ASSUMED image width10m, four unarranged requests with0.65m front-use depth. This is not a real measurement. Generate, preview, then explicitly apply.");
 announce("Four demo requests loaded. The10m width is an explicit test assumption.");
}
async function initializeGraphPlannerUI(){
 document.title="Room Planner · Refined wall graph";document.querySelector(".header-note").textContent="EF2039 · Graph-driven planning";
 const controls=createNode("section","panel graph-geometry-controls");
 controls.innerHTML='<span class="ownership-badge owner-ai">AI WALL GEOMETRY</span><h2>Use the restored wall graph</h2><p>Compare wall sources while keeping your furniture, dimensions, door swings and front-use rules.</p><label for="graph-wall-version">Active wall geometry</label><select id="graph-wall-version"><option value="current_v2">Before: existing v2 contour walls</option><option value="refined_mask">Control: refined decoder masks only</option><option value="refined_graph" selected>After: refined graph constraints</option></select><p id="graph-active-summary" role="status"></p><label><input type="checkbox" id="graph-show-edges" checked> Show the connected graph used by this version</label><details><summary>Try the recorded comparison setup</summary><p>These CubiCasa scans have no verified physical scale. The experiment assumes an image width of10m solely to compare the same furniture requests.</p><button id="graph-load-requests" class="button button-outline">Load four paired-test requests</button><p id="graph-demo-status" class="input-help" role="status">Your current layout stays unchanged until you load this setup.</p></details><p><a href="RoomPlannerGraphComparison.html">Measured before / after comparison</a> · <a href="https://github.com/wodoa44-dot/TermProj_infgi/blob/main/docs/graph_planner_integration/RUNNING.md">Setup and verification</a> · <a href="RoomPlannerAdapted.html">Preserved previous planner</a></p>';
 document.querySelector(".detection-banner").after(controls);
 const label=createNode("label");label.htmlFor="graph-search-seed";label.textContent="Search seed (same value for paired comparison)";
 const input=createNode("input");input.id="graph-search-seed";input.type="number";input.min="0";input.max="2147483647";input.value="2039";input.step="1";label.append(input);element("run-optimizer").before(label);
 element("graph-wall-version").onchange=e=>chooseGraphVersion(e.target.value);
 element("graph-show-edges").onchange=renderGraphPlannerOverlay;element("graph-load-requests").onclick=loadGraphDemoRequests;
 input.onchange=()=>invalidatePlannerResults("Search seed changed. Generate again to update suggestions.");
 element("floor-canvas").insertBefore(createSvgNode("g",{id:"graph-planner-layer","pointer-events":"none"}),element("floor-furniture-layer"));
 element("structure-method").closest("section").hidden=true;
 const oldRefresh=refreshFloor;refreshFloor=function(...args){const value=oldRefresh(...args);refreshGraphPlannerUI();return value;};
 const oldRender=renderFloorGeometry;renderFloorGeometry=function(...args){const value=oldRender(...args);renderGraphPlannerOverlay();return value;};
 const oldExperience=refreshExperienceUI;refreshExperienceUI=function(...args){const value=oldExperience(...args);refreshGraphPlannerUI();return value;};
 const oldLoad=loadFloorPlan;loadFloorPlan=async function(...args){await oldLoad(...args);element("graph-search-seed").value=String(floorState.plan?.graphSearchSeed??2039);refreshGraphPlannerUI();};
 const oldRun=runAutomaticPlanner;runAutomaticPlanner=async function(){
  const seed=Number(input.value);if(!Number.isInteger(seed)||seed<0||seed>2147483647)return announce("Use an integer search seed between0 and2147483647.");
  plannerExtra.revision=seed-2039;if(floorState.plan)floorState.plan.graphSearchSeed=seed;await oldRun();
 };element("run-optimizer").onclick=runAutomaticPlanner;
 const oldEndpoint=endpointFor;endpointFor=function(manifest,fallback){
  return manifest?.release?.modelId==="room-planner-refined-graph-v1"?
   (window.FIELDWORK_CONFIG?.apiBase||"").replace(/\/$/,"")+"/api/floorplan/graph/analyze":oldEndpoint(manifest,fallback);
 };
 element("connect-inference").onclick=async()=>{
  try{
   const base=element("inference-address").value.trim().replace(/\/$/,"");
   if(base&&!/^https?:\/\/[^\s]+$/.test(base))throw Error("Use an http or https model-service address.");
   const response=await fetch(base+"/api/graph-health");if(!response.ok)throw Error("No graph model service was found at this address.");
   const result=await response.json();if(result.modelId!=="room-planner-refined-graph-v1")throw Error("This service does not provide the selected graph model.");
   window.FIELDWORK_CONFIG={apiBase:base};setStatus("inference-status",result.status==="ready"?"Graph model service connected. New-image analysis uses refined graph placement obstacles.":"Service connected. Complete its one-time official-model setup before inference.");
  }catch(error){setStatus("inference-status",error.message);}
 };
 element("floor-apply-scale").addEventListener("click",()=>{if(floorState.reference&&floorState.pixelsPerMeter&&floorState.plan){floorState.plan.graphDemoScale=false;delete floorState.plan.graphDemoCalibration;setStatus("graph-demo-status","A user-measured reference replaced the paired-test scale assumption.");}});
 document.addEventListener("change",refreshGraphPlannerUI);window.addEventListener("resize",refreshGraphPlannerUI);
 try{graphPlannerUI.demo=await readJson("data/graph_planner_demo.json");}catch(error){setStatus("graph-demo-status","Recorded request setup unavailable: "+error.message);}
 refreshGraphPlannerUI();
}
initializeGraphPlannerUI();
