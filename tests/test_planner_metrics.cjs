/* UI regressions on a synthetic measured room, using the real parser/validator.
 * Saved legacy metadata is a contract fixture, not a measured layout result. */
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const optimizer=require("../dist/optimizer.js");
class NodeFixture{
  constructor(tag="div"){this.tagName=tag;this.children=[];this.attributes={};this.dataset={};this.style={};this.value="";this.checked=false;this.hidden=false;this.disabled=false;this.classList={contains:()=>false,add(){},remove(){}};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(key,value){this.attributes[key]=String(value);}
}
const fields=new Map(),field=id=>{if(!fields.has(id))fields.set(id,new NodeFixture());return fields.get(id);};
const text=node=>[node.textContent||"",...(node.children||[]).map(text)].join(" ");
const captured=[];
const instrumented={...optimizer,validate(plan,items,ppm,options){captured.push(options.walkwayM);return optimizer.validate(plan,items,ppm,options);}};
let app=fs.readFileSync("dist/app.js","utf8"),planner=fs.readFileSync("dist/planner-ui.js","utf8");
app=app.slice(0,app.lastIndexOf("initializeEvents();"));planner=planner.slice(0,planner.lastIndexOf("extraPlannerUI();"));
vm.runInNewContext(app+planner+String.raw`
  let checks=0;
  const check=(label,fn)=>{try{fn();checks++;}catch(error){error.message=label+': '+error.message;throw error;}};
  const rect=(x,y,w,h)=>[[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
  floorState.plan={id:'synthetic-metric-room',imageSize:{width:600,height:500},rooms:[{id:'room',name:'Living room',polygon:rect(0,0,600,500)}],walls:[],doors:[{id:'door',polygon:rect(0,180,8,100)}],windows:[],fixtures:[]};
  floorState.pixelsPerMeter=100;floorState.furniture=[{id:'desk',label:'Desk',type:'desk',x:330,y:220,widthM:1,depthM:.6,rotation:0}];
  element('walkway-width').value='0.5';element('planner-requirements').value='keep 0.6 m walkway';element('planner-show-routes').checked=true;
  renderPlanner3D=()=>{};refreshFloor=()=>{};
  check('grammar walking width is the effective width',()=>assert.equal(plannerWalkwayM(),.6));
  check('apply and current-route validation honor the same grammar width',()=>{
    applyAlternative({items:floorState.furniture.map(item=>({...item})),unplaced:[]});
    updateExtraPlanner();assert.ok(captured.length>=2);assert.ok(captured.every(width=>width===.6));
    assert.match(element('walkway-summary').textContent,/0\.60 m walking width/);
  });
  check('footprint and walking states remain separate',()=>{
    const output=text(element('planner-validation-summary'));
    assert.match(output,/Footprints: no conflicts in supplied geometry/);assert.match(output,/Walking access: evaluated checks passed/);
    assert.match(output,/No wall regions/);assert.match(output,/any reachable side/);
  });
  check('real routes retain accessible target labels and portable titles',()=>{
    const paths=element('floor-route-layer').children;assert.ok(paths.length>0);
    for(const path of paths){assert.ok(path.attributes['aria-label']);assert.equal(path.children[0].tagName,'title');assert.equal(path.children[0].textContent,path.attributes['aria-label']);}
  });
  const actual=LayoutOptimizer.validate(floorState.plan,floorState.furniture,100,{walkwayM:.6});
  check('null metrics differ from measured zero and old connectivity',()=>{
    assert.equal(plannerPercent(null),'n/a');assert.equal(plannerPercent(0),'0.0%');
    assert.match(plannerNavigationText({connectivity:1}),/Legacy connectivity 100\.0%/);
    assert.match(plannerNavigationText(actual.navigation),/Circulation quality/);
  });
  check('final access certification and older saved scores are distinguished',()=>{
    assert.match(plannerNavigationText(actual.navigation),/Final furniture access passed on 0\.10 m grid/);
    assert.match(plannerNavigationText({...actual.navigation,accessCertification:null}),/not recorded for this result; generate again/);
    assert.match(plannerNavigationText({...actual.navigation,accessCertification:{passed:false,actualGridStepM:.1}}),/Final furniture access requires review/);
  });
  check('cards retain original requests and all unplaced reasons',()=>{
    plannerExtra.requests=[...floorState.furniture,{id:'large'}];
    showAlternatives({walkwayM:.6,alternatives:[{objective:'circulation',items:floorState.furniture,unplaced:[{id:'large',label:'Large desk',reason:'Cannot fit in supplied room'}],score:70,components:{placement:.5,circulation:actual.navigation.quality,balance:.7,preference:.5},navigation:actual.navigation}]});
    const output=text(element('layout-alternatives'));assert.match(output,/1 \/ 2 requested items placed/);assert.match(output,/Circulation quality/);assert.match(output,/Large desk: Cannot fit/);
    showAlternatives({alternatives:[{objective:'circulation',items:floorState.furniture,unplaced:[],score:80,components:{placement:1,circulation:1,balance:.5},navigation:{connectivity:1}}]});
    assert.match(text(element('layout-alternatives')),/Legacy connectivity/);
  });
  check('missing doors are unavailable, not a perfect door result',()=>{
    floorState.plan.doors=[];updateExtraPlanner();const output=element('walkway-summary').textContent;
    assert.match(output,/door route efficiency n\/a/);assert.match(output,/No door routes evaluated/);
    assert.match(text(element('planner-validation-summary')),/No door regions: door clearance and door routes not evaluated/);
  });
  check('without a grammar override the current numeric width is used',()=>{
    element('planner-requirements').value='desk centered';element('walkway-width').value='.7';assert.equal(plannerWalkwayM(),.7);
  });
  check('an invalid footprint does not claim a passed walking check',()=>{
    floorState.furniture[0].x=-100;updateExtraPlanner();const output=text(element('planner-validation-summary'));
    assert.match(output,/Footprints: review required/);assert.match(output,/Walking access: not evaluated/);
    assert.match(element('walkway-summary').textContent,/until footprint conflicts are corrected/);
  });
  console.log('PASS: '+checks+' planner metric/width/route/legacy UI workflows on a synthetic measured room.');
`,{assert,text,captured,console,LayoutOptimizer:instrumented,localStorage:{getItem:()=>null},Option:class extends NodeFixture{constructor(label,value){super('option');this.textContent=label;this.value=value;}},document:{getElementById:field,createElement:tag=>new NodeFixture(tag),createElementNS:(_,tag)=>new NodeFixture(tag),createTextNode:value=>({textContent:value,children:[]})},setTimeout,clearTimeout});
