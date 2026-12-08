/* Separate user decisions, neural detection and explicitly accepted suggestions.
 * Moving controls keeps their original handlers and IDs intact. A preview is
 * transient: it never changes furniture, locks, calibration or saved layouts.
 */
"use strict";

function suggestionName(alternative) {
  return {space:"Furniture fit",circulation:"Walking routes",balance:"Balance"}[alternative?.objective] || "Layout";
}

function renderSuggestionPreview() {
  const layer=element("floor-suggestion-layer"),banner=element("suggestion-preview-bar");
  if(!layer||!banner)return;
  layer.replaceChildren();
  const candidate=plannerExtra.preview,visible=!!candidate&&!plannerExtra.stale;
  banner.hidden=!visible;
  element("floor-canvas-container").classList.toggle("has-layout-preview",visible);
  if(!visible)return;
  element("suggestion-preview-title").textContent=suggestionName(candidate)+" preview — your layout has not changed";
  for(const item of candidate.items||[]) {
    const points=LayoutOptimizer.corners(item,floorState.pixelsPerMeter);
    const shape=createSvgNode("polygon",{points:points.map(p=>p.join(",")).join(" "),
      fill:"#27ad9970",stroke:"#087e70","stroke-width":2,"stroke-dasharray":"6 3",
      "vector-effect":"non-scaling-stroke","pointer-events":"none"});
    const title=createSvgNode("title");title.textContent="Suggested: "+(item.label||item.type);shape.append(title);layer.append(shape);
    const label=createSvgNode("text",{x:item.x,y:item.y,"font-size":Math.max(12,floorState.plan.imageSize.width/100),
      "text-anchor":"middle",fill:"#07594e",stroke:"white","stroke-width":2,"paint-order":"stroke",
      "pointer-events":"none"});label.textContent=item.label||item.type;layer.append(label);
  }
  if(element("planner-show-routes").checked)for(const route of candidate.navigation?.routes||[]) {
    if(route.length>1)layer.append(createSvgNode("polyline",{points:route.map(p=>p.join(",")).join(" "),
      fill:"none",stroke:"#087e70","stroke-width":3,"stroke-dasharray":"7 4",
      "vector-effect":"non-scaling-stroke","pointer-events":"none"}));
  }
}

function refreshExperienceUI() {
  if(!element("setup-next"))return;
  const plan=floorState.plan,scaled=!!floorState.pixelsPerMeter,count=floorState.furniture.length;
  const ready=!!plan&&scaled&&count>0&&(plan.rooms||[]).length>0;
  const learned=!!plan?.learnedModelSelection,manual=plan?.mode==="manual"||plan?.detectionCleared===true;
  const edited=plan?.manualGeometryEdits||["rooms","walls","doors","windows","fixtures"].some(k=>(plan?.[k]||[]).some(f=>f.manual));
  element("setup-next").textContent=!plan?"Choose a floor plan":!scaled?"Next: set a measured scale":!plan.rooms.length?"Next: mark usable room space":!count?"Next: add your furniture":"Ready to request suggestions";
  element("setup-counts").textContent=(scaled?"Scale set":"Scale not set")+" · "+count+" items · "+floorState.furniture.filter(i=>i.locked).length+" locked";
  element("detection-role").className="ownership-badge "+(manual?"owner-user":"owner-ai");
  document.querySelector(".detection-banner").classList.toggle("is-user",manual);
  element("detection-role").textContent=manual?"YOUR GEOMETRY":"AI DETECTED";
  element("detection-name").textContent=manual?"Your measured or corrected room":learned?"Trained CNN + HAWP + Gate":plan?"Pretrained floorplan reference":"Choose a plan to begin";
  element("detection-summary").textContent=plan?(plan.walls||[]).length+" wall shapes · "+(plan.doors||[]).length+" door shapes"+(edited?" · includes your corrections":""):"Model outlines are editable.";
  element("model-quality-note").hidden=!learned||manual;
  const adapted=!manual&&plan?.learnedModelSelection?.modelId==="room-planner-native-adaptation-v2",quality=plan?.adaptationComparison;
  if(adapted){
    element("detection-name").textContent=plan.learnedModelSelection.stage==="gate"?"Pretrained CNN + HAWP · learned Gate":"Fine-tuned CNN/HAWP heads + learned Gate";
    element("model-quality-note").textContent=quality?"Original-demo Wall IoU: reference "+(100*quality.pretrained).toFixed(1)+"% · previous trained "+(100*quality.v1).toFixed(1)+"% · native-data trained "+(100*quality.adapted).toFixed(1)+"%. This is a reused diagnostic scan.":"Native-data trained preview. Review geometry and inspect the fixed-cohort comparison.";
  }else element("model-quality-note").textContent="Trained preview: wall overlap was lower on all 3 original demos. Compare the reference and review boundaries before planning.";
  const link=element("compare-model-link"),distPath=/\/dist\//.test(location.pathname);
  link.href=(distPath?"../":"")+(adapted?"RoomPlannerAdaptation.html":learned?"RoomPlanner.html":"RoomPlannerLearned.html");
  link.textContent=adapted?"Inspect before / after results ↗":learned?"Compare pretrained reference ↗":"Open trained-model preview ↗";
  const button=element("run-optimizer");button.disabled=!ready||plannerExtra.busy===true;
  button.textContent=plannerExtra.busy?"Finding suggestions…":"Suggest layouts";
  element("suggestion-readiness").textContent=ready?"Your choices stay fixed until you apply a suggestion.":element("setup-next").textContent+".";
  const state=element("suggestions-state");
  state.textContent=plannerExtra.stale?"Inputs changed — generate again":plannerExtra.active?"Suggestion applied":plannerExtra.result?.alternatives?.length?"Choose a suggestion":plannerExtra.result?"No suggestion found":"Waiting for your settings";
  const doorCount=plan?.doors?.length||0,reviewed=(plan?.doors||[]).filter(d=>d.swing).length;
  element("ownership-door-status").textContent=doorCount?reviewed+" / "+doorCount+" door swings reviewed":"Add door clearances when known";
  renderSuggestionPreview();
}

function initializeExperienceUI() {
  const sidebar=document.querySelector(".planner-sidebar"),column=document.querySelector(".canvas-column");
  const header=createNode("div","user-control-header");
  header.innerHTML='<span class="ownership-badge owner-user">YOU CONTROL</span><h2>Your room, your rules</h2><p id="setup-counts"></p><button id="setup-next" class="setup-next-action" type="button"></button>';
  sidebar.prepend(header);
  const adapted=window.ROOM_PLANNER_RELEASE?.modelProfile==="adapted",trained=adapted||window.ROOM_PLANNER_RELEASE?.modelProfile==="learned_joint";
  document.title=adapted?"Room Planner · Native-data Preview":trained?"Room Planner · Trained Preview":"Room Planner · Reference";
  document.querySelector(".header-note").textContent=adapted?"EF2039 · Native-data preview":trained?"EF2039 · Trained preview":"EF2039 · Reference model";
  element("setup-next").onclick=()=>{
    const target=!floorState.plan?element("floor-sample-select"):!floorState.pixelsPerMeter?element("floor-reference-button"):!floorState.plan.rooms.length?element("room-new-width"):!floorState.furniture.length?element("furniture-palette"):element("run-optimizer");
    const folded=target.closest("details");if(folded)folded.open=true;
    sidebar.scrollTop+=target.getBoundingClientRect().top-sidebar.getBoundingClientRect().top-header.offsetHeight-16;
  };
  const workflow=createNode("nav","ownership-workflow");
  workflow.setAttribute("aria-label","Planning workflow");
  workflow.innerHTML='<span><b>1</b> Review the AI outline</span><span><b>2</b> Set your dimensions & furniture</span><span><b>3</b> Preview, then apply</span>';
  document.querySelector(".floor-heading").after(workflow);
  const source=createNode("section","detection-banner");
  source.setAttribute("aria-label","Model detection source");
  source.innerHTML='<div><span id="detection-role" class="ownership-badge owner-ai">AI DETECTED</span><strong id="detection-name"></strong><p id="detection-summary"></p></div><a id="compare-model-link" target="_blank" rel="noopener"></a><p id="model-quality-note" class="model-pilot-note" hidden>Trained preview: wall overlap was lower on all 3 original demos. Compare the reference and review boundaries before planning.</p>';
  column.prepend(source);
  const panel=document.querySelector(".optimization-panel");
  panel.id="layout-suggestions";
  panel.querySelector("h2").textContent="Suggested layouts";
  panel.querySelector(".status-pill").id="suggestions-state";
  panel.querySelector("p").textContent="The layout search checks your geometry, furniture and walking space. Preview an option, then choose whether to apply it.";
  const role=createNode("span","ownership-badge owner-ai","LAYOUT SUGGESTIONS");
  panel.prepend(role);
  const settings=createNode("section","sidebar-section suggestion-settings");
  settings.innerHTML='<div class="section-title"><span class="step-badge">04</span><h2>Your placement preferences</h2></div><p class="input-help">Tell the search what matters to you. You choose whether to apply its suggestions.</p>';
  const textarea=element("planner-requirements"),grammar=textarea.nextElementSibling;
  grammar.textContent="Try: desk near window; bed in bedroom; keep 0.6 m walkway. Requests outside these patterns are flagged as unsupported.";
  settings.append(panel.querySelector('label[for="planner-requirements"]'),textarea,grammar);
  const actions=element("run-optimizer").parentElement;
  settings.append(element("walkway-width").closest("label"),element("run-optimizer"));
  const readiness=createNode("p","input-help");readiness.id="suggestion-readiness";settings.append(readiness);
  const jump=createNode("a","suggestions-jump","View suggestions ↓");jump.href="#layout-suggestions";settings.append(jump);
  const manualSection=element("room-new-width").closest("section");
  sidebar.insertBefore(settings,manualSection);
  const viewTools=createNode("div","view-controls");
  viewTools.append(element("planner-show-3d"),element("planner-show-routes").closest("label"));
  column.querySelector(".canvas-toolbar").after(viewTools);
  if(!actions.children.length)actions.remove();
  element("checks-title").textContent="Your current layout checks";
  element("layout-list-title").textContent="Your furniture";
  element("planner-show-3d").textContent="View applied layout in 3D";
  const old3d=element("planner-show-3d").onclick;
  element("planner-show-3d").onclick=()=>{old3d();if(!element("planner-3d").hidden)element("planner-3d").scrollIntoView({behavior:"smooth",block:"center"});};
  const previewBar=createNode("div","suggestion-preview-bar");previewBar.id="suggestion-preview-bar";previewBar.hidden=true;
  previewBar.innerHTML='<div><span class="ownership-badge owner-ai">PREVIEW ONLY</span><strong id="suggestion-preview-title"></strong><small>Teal = suggestion. Faded blue = your current furniture.</small></div><button id="apply-preview" class="button button-primary">Apply to my layout</button><button id="close-preview" class="text-button">Close preview</button>';
  element("floor-canvas-container").before(previewBar);
  element("floor-canvas").append(createSvgNode("g",{id:"floor-suggestion-layer","pointer-events":"none"}));
  element("apply-preview").onclick=()=>{if(plannerExtra.preview)applyAlternative(plannerExtra.preview);};
  element("close-preview").onclick=()=>{plannerExtra.preview=null;showAlternatives(plannerExtra.result);refreshExperienceUI();};
  const doorStatus=createNode("span","input-help");doorStatus.id="ownership-door-status";
  element("operation-door").closest("section").prepend(doorStatus);
  function fold(section,title) {
    const details=createNode("details","control-details"),summary=createNode("summary","",title);
    details.append(summary);section.before(details);details.append(section);return details;
  }
  fold(manualSection,"Draw or correct room geometry");
  const doorDetails=fold(element("operation-door").closest("section"),"Review door swings & clearance");
  doorDetails.querySelector("summary").append(doorStatus);
  fold(element("structure-method").closest("section"),"Inspect AI line evidence");
  document.addEventListener("input",refreshExperienceUI);
  document.addEventListener("change",refreshExperienceUI);
  refreshExperienceUI();
  if(typeof fitPlannerSettings==="function")fitPlannerSettings();
}

initializeExperienceUI();
