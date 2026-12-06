"use strict";
/* Real retained model contours may lack IDs; selection must preserve geometry. */
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const manifest=JSON.parse(fs.readFileSync("dist/data/floorplans.json","utf8"));
const source=fs.readFileSync("dist/app.js","utf8");
const examples=manifest.samples.map(sample=>sample.doors);
vm.runInNewContext(source.slice(0,source.lastIndexOf("initializeEvents();"))+`
  for(const input of examples){
    const snapshot=JSON.stringify(input),output=reviewedDoorIdentifiers(input);
    assert.equal(output.length,input.length);assert.equal(new Set(output.map(d=>d.id)).size,input.length);
    assert(output.every(d=>typeof d.id==='string'&&d.id.length));
    assert.equal(JSON.stringify(input),snapshot,'Never mutate the original model record');
    output.forEach((door,index)=>assert.strictEqual(door.polygon,input[index].polygon));
    assert.equal(JSON.stringify(reviewedDoorIdentifiers(output)),JSON.stringify(output),'Export/restore identifiers remain stable');
  }
  const ambiguous=[{id:'door-1',polygon:[]},{polygon:[]},{id:'door-1',polygon:[]}];
  const normalized=reviewedDoorIdentifiers(ambiguous);assert.equal(new Set(normalized.map(d=>d.id)).size,3);assert.equal(normalized[0].id,'door-1');
`,{assert,examples,console,localStorage:{getItem:()=>null},document:{getElementById:()=>null},setTimeout,clearTimeout});
console.log("PASS: three real sample Door lists and duplicate-ID fixture retain geometry and stable selectable identifiers.");
