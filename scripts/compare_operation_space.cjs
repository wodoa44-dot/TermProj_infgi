"use strict";
/* Three-arm comparison: archived search, grid+operation constraints, and
 * architectural anchors+the same operation constraints. No neural inference.
 */
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {callWorker,makeInput,stable}=require("./compare_arrangements.cjs");
const ROOT=path.resolve(__dirname,".."),DIRECTORY=path.join(ROOT,"docs/operation_space_improvement");
const sha=value=>crypto.createHash("sha256").update(value).digest("hex"),fileSha=file=>sha(fs.readFileSync(file));
const read=file=>JSON.parse(fs.readFileSync(file,"utf8")),rel=file=>path.relative(ROOT,file).replaceAll("\\","/");
const METHODS=["before","usage_grid","architectural"];
const SOURCES=["scripts/compare_operation_space.cjs","scripts/compare_arrangements.cjs","scripts/operation_oracle.py","scripts/prepare_operation_cases.py","scripts/evaluate_operation_space.py","dist/usage-geometry.js","dist/floorplan-method.js"];
function hashes(){return Object.fromEntries(SOURCES.map(name=>[name,sha(fs.readFileSync(path.join(ROOT,name),"utf8").replaceAll("\r\n","\n"))]));}
async function main(){
  if(process.argv[2]!=="--output-dir"||!process.argv[3])throw Error("Use --output-dir NEW_DIRECTORY");
  const output=path.resolve(ROOT,process.argv[3]);if(!output.startsWith(ROOT+path.sep)||fs.existsSync(output))throw Error("Choose a new unused directory within the repository");
  const protocol=read(path.join(DIRECTORY,"protocol.json")),selection=read(path.join(DIRECTORY,"selection.json")),cases=read(path.join(DIRECTORY,"cases.json")).cases;
  const filenames={before:path.join(ROOT,protocol.baselineSource),usage_grid:path.join(ROOT,"dist/optimizer.js"),architectural:path.join(ROOT,"dist/optimizer.js")};
  const binding={protocolSha256:fileSha(path.join(DIRECTORY,"protocol.json")),casesSha256:fileSha(path.join(DIRECTORY,"cases.json")),baselineSourceSha256:fileSha(filenames.before),candidateSourceSha256:fileSha(filenames.architectural),sourceSha256:hashes()};
  for(const key of Object.keys(binding))if(stable(selection[key])!==stable(binding[key]))throw Error("Frozen binding changed: "+key);
  const startedAtUtc=new Date().toISOString(),rows=Object.fromEntries(METHODS.map(m=>[m,[]]));fs.mkdirSync(output,{recursive:true});const journal=path.join(output,"runs.ndjson");fs.writeFileSync(journal,"",{flag:"wx"});
  let sequence=0;
  for(const record of cases)for(const seed of [2039,2040,2041]){
    const common=makeInput(record,4);common.options.seed=seed;const inputSha256=sha(stable(common)),offset=sequence++%3,order=[...METHODS.slice(offset),...METHODS.slice(0,offset)];const printed={};
    for(const method of order){
      const input=JSON.parse(JSON.stringify(common));if(method!=="before")input.options.candidateMode=method==="usage_grid"?"grid":"architectural";
      const result=await callWorker(filenames[method],fileSha(filenames[method]),input);
      const row={caseId:record.id,seed,method,inputSha256,methodOptions:input.options,status:result.ok?"ok":result.timedOut?"timeout":"error",timedOut:!!result.timedOut,error:result.error||null,runtimeMs:result.runtimeMs,work:result.work||null,result:result.result||null};rows[method].push(row);fs.appendFileSync(journal,JSON.stringify(row)+"\n");printed[method]={status:row.status,ms:row.runtimeMs,placed:row.result?.alternatives.map(a=>a.items.length)};
    }
    console.log(JSON.stringify({caseId:record.id,seed,methods:printed}));
  }
  if(fileSha(filenames.before)!==binding.baselineSourceSha256||fileSha(filenames.architectural)!==binding.candidateSourceSha256||stable(hashes())!==stable(binding.sourceSha256)||fileSha(path.join(DIRECTORY,"cases.json"))!==binding.casesSha256)throw Error("Sources changed during the run; partial journal retained");
  const manifest={schemaVersion:1,...binding,selectionSha256:fileSha(path.join(DIRECTORY,"selection.json")),startedAtUtc,finishedAtUtc:new Date().toISOString(),caseCount:cases.length,seeds:[2039,2040,2041],timing:"Fresh sequential workers in rotating arm order; optimize only after module load; startup/transfer and external oracle excluded; 15s wall cap",environment:{node:process.version,platform:process.platform,arch:process.arch},scope:"Controlled three-arm comparison on synthetic fixtures and known model geometry; no unseen-model or equal-compute claim",methods:{}};
  for(const method of METHODS){const filename=path.join(output,method+".json");fs.writeFileSync(filename,JSON.stringify({schemaVersion:1,method,runs:rows[method]})+"\n",{flag:"wx"});manifest.methods[method]={path:rel(filename),sha256:fileSha(filename),runs:rows[method].length};}
  fs.writeFileSync(path.join(output,"comparison.json"),JSON.stringify(manifest,null,2)+"\n",{flag:"wx"});console.log(JSON.stringify(manifest.methods,null,2));
}
if(require.main===module)main().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
module.exports={hashes};
