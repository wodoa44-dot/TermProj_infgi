"use strict";
/* Regress the two published access failures without changing their geometry,
 * requests, walking width, or the old source snapshot. No CNN inference runs.
 */
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const ROOT=path.resolve(__dirname,".."),old=require("../dist/optimizer-before-access.js"),current=require("../dist/optimizer.js");
const read=name=>JSON.parse(fs.readFileSync(path.join(ROOT,name),"utf8"));
const caseRecord=read("docs/arrangement_improvement/cases.json").cases.find(c=>c.id==="actual-03");
const raw=read("docs/arrangement_improvement/holdout/candidate.json"),ppm=caseRecord.calibration.pixelsPerMeter;
let checked=0;
for(const [seed,index] of [[2039,1],[2041,2]]){
  const alternative=raw.runs.find(r=>r.caseId==="actual-03"&&r.seed===seed).result.alternatives[index];
  assert(old.validate(caseRecord.plan,alternative.items,ppm,{walkwayM:.5}).valid);
  assert(current.validate(caseRecord.plan,alternative.items,ppm,{navigation:false}).valid,"The defect concerns access, not footprint overlap");
  const revised=current.validate(caseRecord.plan,alternative.items,ppm,{walkwayM:.5});
  assert(!revised.valid,"A known unserved layout must not retain an access-passed badge");
  assert.equal(revised.navigation.accessCertification.passed,false);
  assert(Math.abs(revised.navigation.gridStepM-.1)<1e-9);
  assert.equal(revised.navigation.walkwayM,.5,"Never shrink the requested walking width");checked++;
}
const before=JSON.stringify(caseRecord),options={seed:2039,restarts:24,maxCandidateTrials:20,qualityCandidates:4,walkwayM:.5};
const result=current.optimize(caseRecord.plan,caseRecord.furniture,ppm,options);
assert.equal(result.alternatives.length,3);
for(const alternative of result.alternatives){
  assert.equal(alternative.items.length,5,"Access repair must preserve every original request on this task");
  assert.equal(alternative.unplaced.length,0);
  assert(alternative.navigation.accessCertification.passed);
  assert.equal(alternative.navigation.accessCertification.placedRequests,5);
  assert(current.validate(caseRecord.plan,alternative.items,ppm,{walkwayM:.5}).valid);
}
assert.equal(JSON.stringify(caseRecord),before);
assert.equal(result.work.gridBuilds,2,"Reuse one proposal grid and one certification grid");
assert.equal(result.certification.checkedLayouts,24);
assert(result.certification.rejectedLayouts.length<=result.certification.checkedLayouts);
assert(result.certification.rejectedLayouts.every(layout=>layout.errors.length>0),"Every recorded rejection needs an actual failed check; better proposals may need no rejection");
assert.deepEqual(result.searchBudget,{restarts:24,maxCandidateTrials:20,feasibleCandidateLimit:4});
checked++;
console.log(JSON.stringify({suite:"furniture-access-repair",passed:checked,scope:"Two frozen failures rejected; three complete replacements generated. Independent GEOS certification is a separate recorded check."}));
