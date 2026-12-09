/* Run identical bounded searches; preserve every result, timeout and exception. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {callWorker}=require("./compare_arrangements.cjs");
const root=path.resolve(__dirname,".."),folder=path.join(root,"docs/graph_planner_integration");
const read=p=>JSON.parse(fs.readFileSync(p,"utf8")),sha=p=>crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
async function main(){
 const protocol=read(path.join(folder,"protocol.json")),cases=read(path.join(folder,"cases.json"));
 for(const [name,digest] of Object.entries(protocol.sources))if(sha(path.join(root,name))!==digest)throw Error("Frozen source changed: "+name);
 if(sha(path.join(folder,"cases.json"))!==protocol.casesSha256)throw Error("Frozen cases changed");
 const destination=path.join(folder,"raw_runs.json");if(fs.existsSync(destination))throw Error("Preserve existing experiment; archive this stage in a new checkout for a rerun.");
 const rows=[],journal=path.join(folder,"runs.ndjson");if(fs.existsSync(journal))throw Error("Preserve interrupted journal");
 const filename=path.join(root,"dist/optimizer.js"),digest=sha(filename),options={restarts:18,walkwayM:.5,candidateMode:"architectural"};
 const tasks=[];
 for(const record of cases.real3)for(const seed of protocol.seeds)for(const arm of protocol.arms)tasks.push({record,seed,arm,plan:record.plans[arm]});
 for(const record of cases.constraintRegression5)for(const seed of protocol.seeds)tasks.push({record,seed,arm:"constraint_regression",plan:record.plan});
 for(const [index,task] of tasks.entries()){
  const input={plan:task.plan,furniture:task.record.furniture,ppm:task.record.calibration.pixelsPerMeter,options:{...options,seed:task.seed}};
  const run=await callWorker(filename,digest,input);
  const row={caseId:task.record.id,arm:task.arm,seed:task.seed,inputSha256:crypto.createHash("sha256").update(JSON.stringify(input)).digest("hex"),...run};
  rows.push(row);fs.appendFileSync(journal,JSON.stringify(row)+"\n");
  console.log(JSON.stringify({done:index+1,total:tasks.length,id:row.caseId,arm:row.arm,seed:row.seed,ok:row.ok,alternatives:row.result?.alternatives.length,runtimeMs:row.runtimeMs}));
 }
 fs.writeFileSync(destination,JSON.stringify({generatedAtUtc:new Date().toISOString(),protocolSha256:sha(path.join(folder,"protocol.json")),rows},null,2)+"\n");
}
main().catch(error=>{console.error(error);process.exitCode=1;});
