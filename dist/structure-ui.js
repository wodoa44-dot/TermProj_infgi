/* Inspect actual pretrained line/junction evidence without hiding release gates.
 * No neural model is downloaded or executed by this browser code.
 */
const structureState = {data:null, previousWalls:new Map()};

function structureEntry(){
  return structureState.data?.samples?.find(sample=>String(sample.id)===String(floorState.plan?.id));
}
function selectedStructureGraph(){
  const mode=element("structure-method")?.value||"ensemble",entry=structureEntry();
  return entry?.[mode]?.structure||floorState.plan?.structure||null;
}
function refreshStructureOverlay(){
  const layer=element("floor-structure-layer");if(!layer)return;
  layer.replaceChildren();
  element("structure-restore").disabled=!structureState.previousWalls.has(floorState.plan?.id);
  const graph=selectedStructureGraph(),entry=structureEntry();
  const summary=element("structure-status");
  if(!graph){summary.textContent="No neural line evidence for this plan. Bundled examples have actual predictions; manual geometry is user supplied.";element("structure-apply").disabled=true;return;}
  const promoted=!!structureState.data?.decision?.promotedMethod;
  summary.textContent=`${graph.junctions.length} typed wall-junction proposals; ${graph.openingPoints.length} opening endpoints; ${graph.lines.length} supported lines. ${graph.acceptedHawpLines} HAWP lines retained from ${graph.rawHawpLines} raw lines. ${promoted?"Evaluated geometry is available for explicit application.":"Candidate masks did not pass promotion gates; established walls remain in use."}`;
  element("structure-apply").disabled=!promoted||!entry||floorState.plan.walls.some(wall=>wall.manual);
  if(!element("structure-show").checked)return;
  for(const line of graph.lines){const [first,last]=line.points;const path=createSvgNode("line",{x1:first[0],y1:first[1],x2:last[0],y2:last[1],stroke:line.source.startsWith("HAWP")?"#c26c26":"#155f96","stroke-width":2,"vector-effect":"non-scaling-stroke","pointer-events":"none"});const title=createSvgNode("title");title.textContent=`${line.source}; semantic support ${Math.round(line.support*100)}%`;path.append(title);layer.append(path);}
  for(const junction of graph.junctions){const point=createSvgNode("circle",{cx:junction.point[0],cy:junction.point[1],r:3,fill:"#8a3e9e",stroke:"white","stroke-width":1,"vector-effect":"non-scaling-stroke","pointer-events":"none"});const title=createSvgNode("title");title.textContent=`${junction.channel<4?"Endpoint":junction.channel<8?"Corner":junction.channel<12?"T junction":"X junction"}; learned channel ${junction.channel}; peak ${junction.score.toFixed(3)} (uncalibrated)`;point.append(title);layer.append(point);}
  for(const endpoint of graph.openingPoints)layer.append(createSvgNode("rect",{x:endpoint.point[0]-3,y:endpoint.point[1]-3,width:6,height:6,fill:"#b48a22","pointer-events":"none"}));
}
function applyStructureWalls(){
  const entry=structureEntry(),method=structureState.data?.decision?.promotedMethod;
  if(!entry||!method)return;
  const plan=floorState.plan;
  if(!structureState.previousWalls.has(plan.id))structureState.previousWalls.set(plan.id,{walls:structuredClone(plan.walls),cleanup:plan.geometryCleanup,source:plan.geometrySource});
  plan.walls=structuredClone(entry[method].walls);plan.structure=structuredClone(entry[method].structure);
  delete plan.geometryCleanup;plan.geometrySource="Explicitly applied, evaluated structural Wall geometry";
  invalidatePlannerResults();renderFloorGeometry();refreshFloor();announce("Evaluated Wall geometry applied. Review existing furniture and regenerate arrangements.");
}
function restoreStructureWalls(){
  const plan=floorState.plan,previous=structureState.previousWalls.get(plan?.id);if(!previous)return;
  plan.walls=structuredClone(previous.walls);plan.geometryCleanup=previous.cleanup;plan.geometrySource=previous.source;
  structureState.previousWalls.delete(plan.id);invalidatePlannerResults();renderFloorGeometry();refreshFloor();announce("Established Wall geometry restored.");
}
async function initializeStructureUI(){
  const panel=createNode("section","sidebar-section");
  panel.innerHTML=`<h2>Line structure analysis</h2><p class="input-help">Inspect learned wall junctions, connected lines and opening endpoints. Blue: CubiCasa; orange: HAWP ensemble; purple: junctions.</p><label><input id="structure-show" type="checkbox"> Show neural line evidence</label><label>Evidence branch<select id="structure-method"><option value="junction">CubiCasa junction + semantic</option><option value="ensemble" selected>CubiCasa + HAWP ensemble</option></select></label><p id="structure-status" class="input-help" role="status">Loading embedded structural predictions.</p><button id="structure-apply" class="button button-outline button-full" disabled>Apply evaluated Wall geometry</button><button id="structure-restore" class="text-button">Restore established walls</button><label><input id="structure-live-analysis" type="checkbox"> Include line models in uploaded-image analysis</label><p class="input-help">New-image line analysis needs the optional local service and explicitly prepared model weights. Bundled evidence requires no download.</p><a href="https://wodoa44-dot.github.io/TermProj_infgi/StructureComparison.html">Inspect architecture and actual comparison</a>`;
  element("floor-app").querySelector(".planner-sidebar").append(panel);
  const layer=createSvgNode("g",{id:"floor-structure-layer","pointer-events":"none"});element("floor-canvas").append(layer);
  element("structure-show").onchange=refreshStructureOverlay;element("structure-method").onchange=refreshStructureOverlay;
  element("structure-apply").onclick=applyStructureWalls;element("structure-restore").onclick=restoreStructureWalls;
  try{structureState.data=await readJson("data/structure_samples.json");refreshStructureOverlay();}catch{setStatus("structure-status","Structural evidence is not bundled in this build. Existing planning remains available.");}
  if(typeof fitPlannerSettings==="function")fitPlannerSettings();
}
initializeStructureUI();
