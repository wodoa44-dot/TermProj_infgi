/* Meaningful spatial diversity is independent of interchangeable furniture IDs. */
"use strict";
const assert=require("node:assert/strict"),O=require("../dist/optimizer.js");
const chair=(id,x,y)=>({id,type:"chair",widthM:.5,depthM:.5,roomId:"room",x,y,rotation:0});
const first={items:[chair("a",100,100),chair("b",300,100)]};
assert.equal(O.different(first,{items:[chair("a",300,100),chair("b",100,100)]},100),false,"Swapping identical copy IDs cannot invent another scene");
assert.equal(O.different(first,{items:first.items.map(i=>({...i,rotation:90}))},100),false,"A square footprint's quarter-turn is the same any-side scene");
assert.equal(O.different(first,{items:first.items.map(i=>({...i,x:i.x+31}))},100),true);
assert.equal(O.different(first,{items:first.items.map(i=>({...i,x:i.x+29}))},100),false);
const bed={...chair("bed",100,100),type:"bed",widthM:1.5,depthM:2};
assert.equal(O.different({items:[bed]},{items:[{...bed,rotation:90}]},100),true,"A rectangular footprint quarter-turn changes usable space");
assert.equal(O.different({items:[{...bed,locked:true}]},{items:[{...bed,x:900,locked:true}]},100),false,"Fixed furniture never contributes a diversity bonus");
console.log("PASS: 6 minimum-assignment, identical-copy and rotation diversity cases.");
