/* User-workflow regressions for furniture locks, stale alternatives and visible
 * constraint overlays. The optimizer itself is tested independently elsewhere. */
"use strict";
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const { performance } = require("node:perf_hooks");
const LayoutOptimizer = require("../dist/optimizer.js");

// A small DOM fixture exercises application handlers without browser startup.
class NodeFixture {
  constructor(tag = "div") {
    this.tagName = tag; this.children = []; this.attributes = {}; this.dataset = {};
    this.style = {}; this.value = ""; this.checked = false; this.disabled = false;
    this.classList = { contains: () => false, add() {}, remove() {}, toggle() {} };
  }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener() {}
  setPointerCapture() {}
  hasPointerCapture() { return false; }
  releasePointerCapture() {}
}
const fields = new Map();
const field = id => { if (!fields.has(id)) fields.set(id, new NodeFixture()); return fields.get(id); };
field("walkway-width").value = ".5";
field("planner-requirements").value = "desk near window";
field("show-room-overlay").checked = true;
let app = fs.readFileSync("dist/app.js", "utf8");
let planner = fs.readFileSync("dist/planner-ui.js", "utf8");
app = app.slice(0, app.lastIndexOf("initializeEvents();"));
planner = planner.slice(0, planner.lastIndexOf("extraPlannerUI();"));

async function main() {
  await vm.runInNewContext(app + planner + `
    (async () => {
      let checks = 0;
      const check = (label, action) => { try { action(); checks++; } catch(error) { error.message=label+': '+error.message;throw error; } };
      const pose = item => JSON.stringify([item.x,item.y,item.rotation,item.widthM,item.depthM]);
      const rectangle = (x,y,w,h) => [[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
      const furniture = () => ({id:'desk',label:'Desk',type:'desk',widthM:1.2,depthM:.6,x:100,y:100,rotation:90,locked:true});
      const reset = () => {
        floorState.plan={id:'fixture',image:'data:image/png;base64,AA==',imageSize:{width:600,height:500},rooms:[{id:'room',name:'Living room',polygon:rectangle(0,0,600,500)}],walls:[],doors:[],windows:[],fixtures:[]};
        floorState.furniture=[furniture()];floorState.selectedId='desk';floorState.pixelsPerMeter=100;floorState.drag=null;
        plannerExtra.result=null;plannerExtra.resultState=null;plannerExtra.stale=false;
      };
      refreshFloor=()=>{};focusFurniture=()=>{};showAlternatives=()=>{};renderUnplaced=()=>{};
      canvasPoint=event=>event.point||{x:100,y:100};
      const event = key => ({key,preventDefault(){},shiftKey:false});
      reset();
      check('locked keyboard and pointer movement',()=>{
        const before=pose(floorState.furniture[0]);
        handleFurnitureKeyboard(event('ArrowRight'),'desk');handleFurnitureKeyboard(event('r'),'desk');
        handleCanvasPointerDown({button:0,pointerId:1,target:{closest:()=>({dataset:{furnitureId:'desk'}})},preventDefault(){}});
        assert.equal(pose(floorState.furniture[0]),before);assert.equal(floorState.drag,null);
      });
      check('locking during drag stops movement',()=>{
        floorState.drag={itemId:'desk',offsetX:0,offsetY:0,pointerId:1};
        const before=pose(floorState.furniture[0]);handleCanvasPointerMove({pointerId:1,point:{x:300,y:300}});
        assert.equal(pose(floorState.furniture[0]),before);assert.equal(floorState.drag,null);
      });
      check('unlocking restores keyboard and pointer movement',()=>{
        const item=floorState.furniture[0];item.locked=false;
        handleFurnitureKeyboard(event('ArrowRight'),'desk');assert.equal(item.x,105);
        handleFurnitureKeyboard(event('r'),'desk');assert.equal(item.rotation,180);
        handleCanvasPointerDown({button:0,pointerId:1,point:{x:105,y:100},target:{closest:()=>({dataset:{furnitureId:'desk'}})},preventDefault(){}});
        handleCanvasPointerMove({pointerId:1,point:{x:155,y:160}});assert.equal(item.x,155);assert.equal(item.y,160);
      });
      reset();
      check('rotation control reflects the selected lock',()=>{
        updateFurnitureProperties();assert.equal(element('furniture-rotate').disabled,true);
        floorState.furniture[0].locked=false;updateFurnitureProperties();assert.equal(element('furniture-rotate').disabled,false);
      });
      reset();
      check('portable records retain boolean locks and reject malformed locks',()=>{
        const record=JSON.parse(JSON.stringify(makeLayoutRecord()));validateImportedLayout(record);
        assert.equal(record.furniture[0].locked,true);
        record.furniture[0].locked='false';assert.throws(()=>validateImportedLayout(record),/lock state/);
      });
      check('stale status and requirements survive restore',()=>{
        plannerExtra.stale=true;plannerExtra.requests=[...floorState.furniture];
        const record=JSON.parse(JSON.stringify(makeLayoutRecord()));plannerExtra.stale=false;
        restoreOptimizationRecord(record);assert.equal(plannerExtra.stale,true);
        assert.equal(plannerExtra.requests[0].locked,true);assert.equal(element('planner-requirements').value,'desk near window');
      });
      reset();
      check('old alternatives cannot move, resize or remove locked furniture',()=>{
        plannerExtra.result={alternatives:[],unplaced:[]};
        const current=floorState.furniture[0];
        assert.ok(lockedAlternativeError([]));
        for(const change of [{x:200},{rotation:0},{widthM:2},{depthM:2}])assert.ok(lockedAlternativeError([{...current,...change}]));
        const before=pose(current);applyAlternative({items:[{...current,x:200}],unplaced:[]});
        assert.equal(pose(floorState.furniture[0]),before);assert.equal(plannerExtra.stale,true);
      });
      reset();
      check('applying a valid arrangement retains current lock and inferred room',()=>{
        const candidate={...floorState.furniture[0],roomId:'room',locked:false};
        applyAlternative({items:[candidate],unplaced:[]});
        assert.equal(floorState.furniture[0].locked,true);assert.equal(floorState.furniture[0].roomId,'room');
      });
      reset();
      check('editing scale invalidates previous alternatives before application',()=>{
        plannerExtra.result={alternatives:[],unplaced:[]};
        plannerExtra.resultState=plannerInputFingerprint();floorState.pixelsPerMeter=120;
        const before=pose(floorState.furniture[0]);applyAlternative({items:[{...floorState.furniture[0]}],unplaced:[]});
        assert.equal(plannerExtra.stale,true);assert.equal(pose(floorState.furniture[0]),before);
      });
      reset();
      check('geometry, requests and locks affect the input signature',()=>{
        let before=plannerInputFingerprint();floorState.plan.fixtures.push({polygon:rectangle(300,300,40,40)});
        assert.notEqual(plannerInputFingerprint(),before);before=plannerInputFingerprint();
        floorState.furniture[0].locked=false;assert.notEqual(plannerInputFingerprint(),before);before=plannerInputFingerprint();
        element('planner-requirements').value='desk centered';assert.notEqual(plannerInputFingerprint(),before);
      });
      reset();
      check('window and fixture overlays include portable styling and provenance',()=>{
        floorState.plan.windows=[{polygon:rectangle(200,0,100,5)}];
        floorState.plan.fixtures=[{polygon:rectangle(300,300,40,40),manual:true}];renderFloorGeometry();
        const shapes=element('floor-feature-layer').children;
        for(const kind of ['window','fixture']) {
          const shape=shapes.find(node=>node.attributes.class?.includes('geometry-'+kind));assert.ok(shape);
          assert.ok(shape.attributes.fill);assert.ok(shape.attributes.stroke);assert.ok(shape.attributes['aria-label']);
          if(kind==='fixture')assert.match(shape.children[0].textContent,/manual correction/);
        }
      });
      reset();floorState.furniture[0].x=-20;
      const before=pose(floorState.furniture[0]);await runAutomaticPlanner();
      check('failed locked optimization preserves editable current furniture',()=>{
        assert.equal(plannerExtra.result.blockedByLockedItems,true);assert.equal(plannerExtra.result.alternatives.length,0);
        assert.equal(pose(floorState.furniture[0]),before);assert.match(element('optimizer-status').textContent,/Locked/);
      });
      console.log('PASS: '+checks+' furniture-lock, editing, portable overlay and restore workflows.');
    })();
  `, {assert,console,performance,LayoutOptimizer,localStorage:{getItem:()=>null},document:{getElementById:field,createElement:tag=>new NodeFixture(tag),createElementNS:(_,tag)=>new NodeFixture(tag)},setTimeout:callback=>{callback();return 0;},clearTimeout:()=>{}});
}
main().catch(error=>{console.error(error);process.exitCode=1;});
