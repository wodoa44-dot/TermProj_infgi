/* Inspect actual model outputs, HAWP-only and measured release gates.
 * Bundled evidence is precomputed. This code downloads no neural model.
 */
const structureState = {data:null, topology:null, fragments:null, previousWalls:new Map()};
const fragmentMethods = new Set(["graph_guarded","keep_all"]);
const topologyMethods = new Set(["junction_v2","ensemble_v2","hawp_raw","hawp_only"]);
function structureMode(){return element("structure-method")?.value||"graph_guarded";}
function structureData(mode=structureMode()){return fragmentMethods.has(mode)?structureState.fragments:topologyMethods.has(mode)?structureState.topology:structureState.data;}
function structureEntry(){
  const mode=structureMode(),data=structureData(mode);
  if(mode==="learned_joint"&&floorState.plan?.learnedModelSelection)return {learned_joint:{walls:floorState.plan.walls,structure:floorState.plan.structure}};
  const bundled=data?.samples?.find(sample=>String(sample.id)===String(floorState.plan?.id));
  return bundled||floorState.plan?.structureComparisons||null;
}
function selectedStructureGraph(){
  const mode=structureMode(),entry=structureEntry();
  if(entry?.[mode])return entry[mode].structure;
  const live=floorState.plan?.structure,liveMethod=live?.method||(live?.ensemble?"ensemble":"junction");
  return live&&mode===liveMethod?live:null;
}
function selectedStructurePromoted(){
  const mode=structureMode(),entry=structureEntry();
  if(!entry?.[mode]||mode.startsWith("hawp"))return false;
  const decision=structureData(mode)?.decision;
  return decision?.promotedMethod===mode&&entry[mode].structure.geometryPromoted===true;
}
function selectedFinalStructure(){
  const selection=floorState.plan?.finalModelSelection;
  return !floorState.plan?.detectionCleared&&structureMode()==="graph_guarded"&&selection?.modelId==="room-planner-structural-final-v1"&&selection.geometryMethod==="graph_guarded";
}
function selectedLearnedStructure(){return !floorState.plan?.detectionCleared&&structureMode()==="learned_joint"&&["room-planner-learned-joint-skv4-pilot-v1","room-planner-native-adaptation-v2"].includes(floorState.plan?.learnedModelSelection?.modelId);}
function refreshStructureOverlay(){
  const layer=element("floor-structure-layer");if(!layer)return;
  layer.replaceChildren();
  element("structure-restore").disabled=!structureState.previousWalls.has(floorState.plan?.id);
  const graph=selectedStructureGraph(),summary=element("structure-status"),mode=structureMode();
  if(!graph){summary.textContent="No evidence for this branch on this plan. Bundled samples and optional version-3 analysis include comparison branches. Manual geometry is user supplied.";element("structure-apply").disabled=true;return;}
  const promoted=selectedStructurePromoted(),finalSelected=selectedFinalStructure(),learnedSelected=selectedLearnedStructure(),hawpOnly=mode.startsWith("hawp");
  const points=hawpOnly?"nodes in the rendered line graph":"typed wall-junction proposals";
  summary.textContent=`${graph.junctions.length} ${points}; ${graph.openingPoints.length} opening endpoints; ${graph.lines.length} lines. ${graph.acceptedHawpLines} HAWP lines retained from ${graph.rawHawpLines}. `+(hawpOnly?`Independent generic-line control; score threshold ${graph.scoreThreshold}. It predicts no semantic walls, doors or scale.`:`${graph.addedWallPixels} added / ${graph.removedWallPixels||0} removed decoder Wall pixels. ${graph.fragmentCounts?`${graph.fragmentCounts.reviewed} short fragments reviewed; ${graph.fragmentCounts.retained} retained; ${graph.fragmentCounts.attached} attached. `:""}${learnedSelected?"Trained pilot walls are active for editing and layout search. Review predictions; selected trained modules are recorded with the model.":finalSelected?"Final project selection is active for walls, collision checks and layout search. Historical accuracy gates remain unmet; the final selection accepts the measured trade-off.":promoted?"This selected branch passed the recorded geometry gates.":"Comparison evidence only. The current plan's wall geometry stays active."}`);
  element("structure-apply").textContent=learnedSelected?"Trained walls active":finalSelected?"Final walls active":"Apply evaluated Wall geometry";
  element("structure-apply").disabled=learnedSelected||finalSelected||!promoted||floorState.plan.walls.some(wall=>wall.manual);
  if(element("structure-show-fragments")?.checked&&graph.fragmentReviews){
    const sx=floorState.plan.imageSize.width/graph.workSize.width,sy=floorState.plan.imageSize.height/graph.workSize.height;
    for(const review of graph.fragmentReviews){const [x,y,x1,y1]=review.workPixelBounds,kept=review.decision==="retained",mark=createSvgNode("rect",{x:x*sx,y:y*sy,width:Math.max(3,(x1-x)*sx),height:Math.max(3,(y1-y)*sy),fill:kept?"#229b7070":"#c64b4b35",stroke:kept?"#167b54":"#b84a4a","stroke-width":2,"vector-effect":"non-scaling-stroke","pointer-events":"none"}),title=createSvgNode("title");title.textContent=`Candidate ${review.decision}: ${(review.reasons||[]).join('; ')}${review.attachment?'; '+review.attachment:''}`;mark.append(title);layer.append(mark);}
  }
  if(!element("structure-show").checked)return;
  for(const line of graph.lines){
    const [first,last]=line.points,path=createSvgNode("line",{x1:first[0],y1:first[1],x2:last[0],y2:last[1],stroke:line.source.startsWith("HAWP")?"#c26c26":"#155f96","stroke-width":2,"vector-effect":"non-scaling-stroke","pointer-events":"none"});
    const title=createSvgNode("title");title.textContent=line.source+(Number.isFinite(line.support)?`; semantic support ${Math.round(line.support*100)}%`:"; no semantic Wall label");path.append(title);layer.append(path);
  }
  for(const junction of graph.junctions){
    const point=createSvgNode("circle",{cx:junction.point[0],cy:junction.point[1],r:3,fill:"#8a3e9e",stroke:"white","stroke-width":1,"vector-effect":"non-scaling-stroke","pointer-events":"none"}),title=createSvgNode("title");
    title.textContent=Number.isFinite(junction.score)?`${junction.channel<4?"Endpoint":junction.channel<8?"Corner":junction.channel<12?"T junction":"X junction"}; learned channel ${junction.channel}; peak ${junction.score.toFixed(3)} (uncalibrated)`:junction.source;point.append(title);layer.append(point);
  }
  for(const endpoint of graph.openingPoints)layer.append(createSvgNode("rect",{x:endpoint.point[0]-3,y:endpoint.point[1]-3,width:6,height:6,fill:"#b48a22","pointer-events":"none"}));
}
function applyStructureWalls(){
  if(!selectedStructurePromoted())return;
  const entry=structureEntry(),method=structureMode(),plan=floorState.plan;
  if(plan.walls.some(wall=>wall.manual))return;
  if(!structureState.previousWalls.has(plan.id))structureState.previousWalls.set(plan.id,{walls:structuredClone(plan.walls),cleanup:plan.geometryCleanup,source:plan.geometrySource,structure:plan.structure});
  plan.walls=structuredClone(entry[method].walls);plan.structure=structuredClone(entry[method].structure);delete plan.geometryCleanup;plan.geometrySource="Explicitly applied, evaluated structural Wall geometry";
  invalidatePlannerResults();renderFloorGeometry();refreshFloor();announce("Evaluated Wall geometry applied. Review furniture and regenerate arrangements.");
}
function restoreStructureWalls(){
  const plan=floorState.plan,previous=structureState.previousWalls.get(plan?.id);if(!previous)return;
  plan.walls=structuredClone(previous.walls);plan.geometryCleanup=previous.cleanup;plan.geometrySource=previous.source;plan.structure=previous.structure;
  structureState.previousWalls.delete(plan.id);invalidatePlannerResults();renderFloorGeometry();refreshFloor();announce("Established Wall geometry restored.");
}
async function initializeStructureUI(){
  const panel=createNode("section","sidebar-section");
  panel.innerHTML=`<h2>Line structure analysis</h2><p class="input-help">The active model supplies the walls. Other branches are inspection overlays. Blue: CubiCasa; orange: HAWP; purple: nodes. Green fragment boxes: retained; red: not restored. Other branches are comparisons.</p><label><input id="structure-show" type="checkbox"> Show neural line evidence</label><label><input id="structure-show-fragments" type="checkbox"> Show fragment decisions</label><label>Evidence branch<select id="structure-method"><option value="learned_joint">Trained CNN + HAWP + Gate</option><option value="graph_guarded" selected>Final CubiCasa + HAWP walls</option><option value="keep_all">Keep all short walls (control)</option><option value="ensemble_v2">Previous improved CubiCasa + HAWP</option><option value="junction_v2">Improved CubiCasa junctions</option><option value="hawp_raw">HAWP only - raw lines</option><option value="hawp_only">HAWP only - selected threshold</option><option value="ensemble">Previous CubiCasa + HAWP</option><option value="junction">Previous CubiCasa junction fusion</option></select></label><p id="structure-status" class="input-help" role="status">Loading embedded predictions.</p><button id="structure-apply" class="button button-outline button-full" disabled>Apply evaluated Wall geometry</button><button id="structure-restore" class="text-button" disabled>Restore established walls</button><p class="input-help">Embedded model samples need no download. New-image analysis uses the selected model profile through a prepared service. HAWP-only overlays never replace semantic obstacles.</p><a href="https://wodoa44-dot.github.io/TermProj_infgi/FragmentComparison.html">Inspect short-wall recovery and joint metrics</a>`;
  element("floor-app").querySelector(".planner-sidebar").append(panel);
  element("floor-canvas").append(createSvgNode("g",{id:"floor-structure-layer","pointer-events":"none"}));
  element("structure-method").value=floorState.plan?.learnedModelSelection||window.ROOM_PLANNER_RELEASE?.modelProfile==="learned_joint"?"learned_joint":"graph_guarded";
  element("structure-show").onchange=refreshStructureOverlay;element("structure-show-fragments").onchange=refreshStructureOverlay;element("structure-method").onchange=refreshStructureOverlay;
  element("structure-apply").onclick=applyStructureWalls;element("structure-restore").onclick=restoreStructureWalls;
  const results=await Promise.allSettled([readJson("data/structure_samples.json"),readJson("data/topology_samples.json"),readJson("data/fragment_samples.json")]);
  if(results[0].status==="fulfilled")structureState.data=results[0].value;
  if(results[1].status==="fulfilled")structureState.topology=results[1].value;
  if(results[2].status==="fulfilled")structureState.fragments=results[2].value;
  refreshStructureOverlay();if(typeof fitPlannerSettings==="function")fitPlannerSettings();
}
initializeStructureUI();
