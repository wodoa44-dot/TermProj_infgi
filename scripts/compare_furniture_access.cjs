"use strict";
/* Repeated regression comparison of the published optimizer and access repair.
 * Each timed call uses original source in a fresh worker, after module load.
 * All tasks were inspected previously; this script makes no holdout claim.
 */
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {callWorker,makeInput,stable}=require("./compare_arrangements.cjs");
const ROOT=path.resolve(__dirname,".."),DIRECTORY=path.join(ROOT,"docs/furniture_access_improvement");
const read=file=>JSON.parse(fs.readFileSync(file,"utf8"));
const sha=file=>crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const digest=value=>crypto.createHash("sha256").update(value).digest("hex");
const rel=file=>path.relative(ROOT,file).replaceAll("\\","/");
function safe(value){const file=path.resolve(ROOT,value);if(!file.startsWith(ROOT+path.sep))throw Error("Paths must stay in this repository");return file;}
const SOURCES=["scripts/compare_furniture_access.cjs","scripts/compare_arrangements.cjs","scripts/evaluate_furniture_access.py","scripts/arrangement_oracle.py"];
function sourceHashes(){return Object.fromEntries(SOURCES.map(name=>[name,digest(fs.readFileSync(path.join(ROOT,name),"utf8").replaceAll("\r\n","\n"))]));}
async function main(argv=process.argv.slice(2)){
  const args={selection:path.join(DIRECTORY,"selection.json")};
  for(let i=0;i<argv.length;i++){
    if(argv[i]==="--output-dir")args.output=safe(argv[++i]);
    else if(argv[i]==="--selection")args.selection=safe(argv[++i]);
    else throw Error("Usage: node scripts/compare_furniture_access.cjs --output-dir NEW_DIRECTORY [--selection FILE]");
  }
  if(!args.output||fs.existsSync(args.output))throw Error("Choose a new unused output directory; frozen reports are never overwritten");
  const protocolPath=path.join(DIRECTORY,"protocol.json"),protocol=read(protocolPath),selection=read(args.selection);
  const casesPath=safe(protocol.casesPath),cases=read(casesPath).cases;
  const filenames={baseline:safe(protocol.baselineSource),candidate:path.join(ROOT,"dist/optimizer.js")};
  const bindings={protocolSha256:sha(protocolPath),casesSha256:sha(casesPath),baselineSourceSha256:sha(filenames.baseline),candidateSourceSha256:sha(filenames.candidate),sourceSha256:sourceHashes(),clippingRuntimeSha256:sha(path.join(ROOT,"dist/vendor/polygon-clipping.umd.min.js"))};
  if(cases.length!==18||new Set(cases.map(c=>c.id)).size!==18)throw Error("Expected the same 18 unique inspected tasks");
  if(bindings.baselineSourceSha256!==protocol.baselineSourceSha256||bindings.casesSha256!==protocol.casesSha256)throw Error("Frozen prior source or input bytes changed");
  for(const key of Object.keys(bindings))if(stable(selection[key])!==stable(bindings[key]))throw Error("Selection binding changed: "+key);
  if(stable(selection.options)!==stable(protocol.fixedInputs))throw Error("Selection options differ from the fixed protocol");
  const startedAtUtc=new Date().toISOString(),selectionHash=sha(args.selection),runs={baseline:[],candidate:[]};
  fs.mkdirSync(args.output,{recursive:true});const journal=path.join(args.output,"runs.ndjson");fs.writeFileSync(journal,"",{flag:"wx"});
  let orderIndex=0;
  for(const record of cases)for(const seed of protocol.fixedInputs.seeds){
    const input=makeInput(record,protocol.fixedInputs.qualityCandidates);input.options.seed=seed;
    const inputSha256=digest(stable(input)),order=orderIndex++%2?["candidate","baseline"]:["baseline","candidate"];
    const pair={};
    for(const method of order){
      const result=await callWorker(filenames[method],bindings[method+"SourceSha256"],input);
      const row={caseId:record.id,partition:record.partition,seed,method,inputSha256,caseSha256:digest(stable(record)),options:input.options,armOrder:order,
        status:result.ok?"ok":result.timedOut?"timeout":"error",runtimeMs:result.runtimeMs,timedOut:!!result.timedOut,error:result.error??null,work:result.work??null,result:result.result??null};
      runs[method].push(row);pair[method]={status:row.status,ms:row.runtimeMs,placed:row.result?.alternatives.map(a=>a.items.length)};
      fs.appendFileSync(journal,JSON.stringify(row)+"\n");
    }
    console.log(JSON.stringify({caseId:record.id,seed,...pair}));
  }
  if(sha(protocolPath)!==bindings.protocolSha256||sha(casesPath)!==bindings.casesSha256||sha(args.selection)!==selectionHash||sha(filenames.baseline)!==bindings.baselineSourceSha256||sha(filenames.candidate)!==bindings.candidateSourceSha256||stable(sourceHashes())!==stable(bindings.sourceSha256))throw Error("Sources or inputs changed during execution; incomplete journal retained");
  const common={schemaVersion:1,scope:"Repeated targeted repair and full regression on previously inspected tasks; not a fresh holdout",...bindings,selectionSha256:selectionHash,selectionPath:rel(args.selection),casesPath:rel(casesPath),protocolPath:rel(protocolPath),startedAtUtc,finishedAtUtc:new Date().toISOString(),options:protocol.fixedInputs,
    timing:{scope:"Original optimize call after module load/input clone in a fresh worker; excludes startup/transfer and external oracle",armOrder:"Sequential alternating arms; no concurrent timed calls",workerWallLimitMs:15000},environment:{node:process.version,platform:process.platform,arch:process.arch}};
  const methodResults={};
  for(const method of ["baseline","candidate"]){const file=path.join(args.output,method+".json");fs.writeFileSync(file,JSON.stringify({...common,method,runs:runs[method]})+"\n",{flag:"wx"});methodResults[method]={path:rel(file),sha256:sha(file),runs:runs[method].length};}
  const file=path.join(args.output,"comparison.json");fs.writeFileSync(file,JSON.stringify({...common,methodResults,journalSha256:sha(journal)},null,2)+"\n",{flag:"wx"});
  console.log(JSON.stringify({output:rel(args.output),methodResults},null,2));
}
if(require.main===module)main().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
module.exports={sourceHashes};
