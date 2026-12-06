"use strict";
/* Paired placement benchmark. No model inference, downloads or UI changes.
 * Timed calls execute the original module. Baseline work counters execute in
 * a separate instrumented CommonJS call, outside timing, and must match on dev.
 */
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {createRequire}=require("node:module");
const {Worker,isMainThread,parentPort,workerData}=require("node:worker_threads");
const {performance}=require("node:perf_hooks");
const ROOT=path.resolve(__dirname,".."),DIRECTORY=path.join(ROOT,"docs/arrangement_improvement");
const BASELINE_SHA="30a0fb4a5c94a1145167b2aa3c1d52fc1fa35156078b0edef2662a0088742c38";
const SEEDS=[2039,2040,2041],TIMEOUT_MS=15000;
const WORK_KEYS=["gridBuilds","candidateProbes","viableCandidates","candidateTrials","validateCalls","navigationCalls","cacheHits","bfsExpansions"];
const BOUND_SCRIPTS=["scripts/compare_arrangements.cjs","scripts/arrangement_oracle.py","scripts/prepare_arrangement_cases.py"];
const sha=value=>crypto.createHash("sha256").update(value).digest("hex");
const shaFile=file=>sha(fs.readFileSync(file));
const canonicalLF=file=>sha(fs.readFileSync(file,"utf8").replace(/\r\n/g,"\n"));
const clone=value=>JSON.parse(JSON.stringify(value));
function stable(value) {
  if(Array.isArray(value))return "["+value.map(item=>stable(item)??"null").join(",")+"]";
  if(value&&typeof value==="object")return "{"+Object.keys(value).filter(k=>value[k]!==undefined).sort().map(k=>JSON.stringify(k)+":"+stable(value[k])).join(",")+"}";
  return JSON.stringify(value);
}
function jsonBytes(value){return JSON.stringify(value,null,2)+"\n";}
function loadJSON(file){return JSON.parse(fs.readFileSync(file,"utf8"));}
function insideRoot(file) {
  const absolute=path.resolve(file),relative=path.relative(ROOT,absolute);
  if(relative.startsWith(".."+path.sep)||relative===".."||path.isAbsolute(relative))throw Error("Use paths within the approved repository");
  return absolute;
}
function relative(file){return path.relative(ROOT,file).split(path.sep).join("/");}
function scriptHashes(){return Object.fromEntries(BOUND_SCRIPTS.map(name=>[name,canonicalLF(path.join(ROOT,name))]));}
function normalizeWork(raw) {
  return Object.fromEntries(WORK_KEYS.map(key=>{
    const value=raw?.[key]??(key==="cacheHits"?raw?.navigationCacheHits:undefined);
    return [key,Number.isInteger(value)&&value>=0?value:null];
  }));
}

function instrumentBaseline(original) {
  let source=original.replace(/\r\n/g,"\n");const patches=[];
  function replace(label,from,to) {
    const count=source.split(from).length-1;
    if(count!==1)throw Error(`Baseline instrumentation anchor ${label} occurs ${count} times; counters unavailable`);
    source=source.replace(from,to);patches.push(label);
  }
  replace("counter storage","  const EPS = 1e-7;","  const EPS = 1e-7;\n  const __benchmarkWork=__work;");
  for(const [name,signature] of [
    ["validateCalls","  function validate(plan,items,ppm,options={}) {"],
    ["gridBuilds","  function makeGrid(plan,ppm,walkwayM) {"],
    ["navigationCalls","  function navigate(plan,items,ppm,walkwayM=.5,givenGrid) {"]])
    replace(name,signature,signature+`\n    __benchmarkWork.${name}++;`);
  replace("cache hits","if(grid.navigationCache?.has(cacheKey))return grid.navigationCache.get(cacheKey);",
    "if(grid.navigationCache?.has(cacheKey)){__benchmarkWork.cacheHits++;return grid.navigationCache.get(cacheKey);}");
  replace("component queue pops","for(let at=0;at<queue.length;at++) {\n        const id=queue[at];",
    "for(let at=0;at<queue.length;at++) {\n        __benchmarkWork.bfsExpansions++;const id=queue[at];");
  replace("shortest-path queue pops","for(let k=0;k<queue.length&&parent[goal]<0;k++){const id=queue[k];",
    "for(let k=0;k<queue.length&&parent[goal]<0;k++){__benchmarkWork.bfsExpansions++;const id=queue[k];");
  replace("candidate probes","const c={...item,x,y,rotation,roomId:room.id};",
    "const c={...item,x,y,rotation,roomId:room.id};__benchmarkWork.candidateProbes++;");
  replace("viable candidates","if(validate(plan,[c],ppm,{navigation:false}).valid)candidates.push(c);",
    "if(validate(plan,[c],ppm,{navigation:false}).valid){candidates.push(c);__benchmarkWork.viableCandidates++;}");
  replace("candidate trials","for(const {c} of candidates.slice(0,20))if(!navigate(plan,[...placed,c],ppm,walkwayM,grid).errors.length){chosen=c;break;}",
    "for(const {c} of candidates.slice(0,20)){__benchmarkWork.candidateTrials++;if(!navigate(plan,[...placed,c],ppm,walkwayM,grid).errors.length){chosen=c;break;}}");
  replace("counter export","return {inside,inFeature,intersects,overlap,hits,corners,contained,validate,makeGrid,navigate,parseRequirements,optimize,different};",
    "return {inside,inFeature,intersects,overlap,hits,corners,contained,validate,makeGrid,navigate,parseRequirements,optimize,different,__benchmarkWork};");
  return {source,patches,instrumentedSourceSha256:sha(source)};
}

function runWorker() {
  const {filename,expectedSha,input,instrumented}=workerData;
  if(shaFile(filename)!==expectedSha)throw Error("Optimizer changed after the benchmark was frozen");
  let engine,instrumentation=null;
  if(instrumented) {
    instrumentation=instrumentBaseline(fs.readFileSync(filename,"utf8"));
    const module={exports:{}};
    const counters=Object.fromEntries(WORK_KEYS.map(key=>[key,0]));
    // Trusted, checksum-pinned repository source is compiled with native Node
    // globals. A contextified VM made global hot-loop operations much slower.
    // Counters remain lexical closure variables, never global proxy accesses.
    const compile=new Function("require","module","exports","__work","__filename","__dirname",
      instrumentation.source+"\n//# sourceURL="+filename.replace(/\\/g,"/")+"#counter-only-commonjs");
    compile.call(module.exports,createRequire(filename),module,module.exports,counters,filename,path.dirname(filename));
    engine=module.exports;
  } else engine=createRequire(__filename)(filename);
  // Module loading, worker startup, cloning and message transfer are excluded.
  const prepared=clone(input),started=performance.now();
  const result=engine.optimize(prepared.plan,prepared.furniture,prepared.ppm,prepared.options);
  const runtimeMs=performance.now()-started;
  const rawWork=instrumented?clone(engine.__benchmarkWork):clone(result.work??null);
  parentPort.postMessage({ok:true,result,runtimeMs,work:normalizeWork(rawWork),rawWork,
    instrumentation:instrumentation?{compilation:"Native in-memory CommonJS function with lexical counters",patches:instrumentation.patches,instrumentedSourceSha256:instrumentation.instrumentedSourceSha256}:null});
}

function callWorker(filename,expectedSha,input,instrumented=false) {
  return new Promise(resolve=>{
    const worker=new Worker(__filename,{workerData:{filename,expectedSha,input,instrumented}});
    let settled=false;
    const finish=async value=>{
      if(settled)return;settled=true;clearTimeout(timer);
      await worker.terminate();resolve(value);
    };
    const timer=setTimeout(()=>finish({ok:false,timedOut:true,runtimeMs:null,result:null,
      error:"15-second worker wall-time cap reached; not a proof of infeasibility"}),TIMEOUT_MS);
    worker.once("message",value=>finish({...value,timedOut:false}));
    worker.once("error",error=>finish({ok:false,timedOut:false,runtimeMs:null,result:null,error:String(error.stack||error)}));
    worker.once("exit",code=>{if(!settled)finish({ok:false,timedOut:false,runtimeMs:null,result:null,error:`Worker exited without a result (code ${code})`});});
  });
}

function parseArguments(argv) {
  const args={partition:"development",protocol:path.join(DIRECTORY,"protocol.json"),cases:path.join(DIRECTORY,"cases.json"),
    baseline:path.join(ROOT,"dist/optimizer-baseline.js"),candidate:path.join(ROOT,"dist/optimizer.js"),qualityCandidates:4};
  const names={"--partition":"partition","--protocol":"protocol","--cases":"cases","--baseline":"baseline","--candidate":"candidate",
    "--output-dir":"outputDir","--selection":"selection","--development-comparison":"developmentComparison","--quality-candidates":"qualityCandidates"};
  for(let i=0;i<argv.length;i++) {
    const flag=argv[i];
    if(flag==="--help"||flag==="-h"){args.help=true;continue;}
    if(flag==="--confirm-holdout"){args.confirmHoldout=true;continue;}
    if(!names[flag]||i+1>=argv.length||argv[i+1].startsWith("--"))throw Error(`Unknown or missing argument ${flag}`);
    args[names[flag]]=argv[++i];
  }
  args.qualityCandidates=Number(args.qualityCandidates);
  if(!["development","holdout"].includes(args.partition))throw Error("Partition must be development or holdout");
  if(!Number.isInteger(args.qualityCandidates)||args.qualityCandidates<1||args.qualityCandidates>20)throw Error("Use 1–20 feasible quality candidates within the fixed 20-trial ceiling");
  return args;
}

function validateSelection(args,binding) {
  if(!args.confirmHoldout||!args.selection)throw Error("Holdout requires --confirm-holdout and a frozen --selection from development review");
  const file=insideRoot(args.selection),selection=loadJSON(file);
  if(selection.schemaVersion!==1||selection.partition!=="development"||typeof selection.frozenAtUtc!=="string"||!selection.rationale)
    throw Error("Selection must be a frozen schemaVersion1 development decision");
  for(const [key,expected] of Object.entries({selectedCandidateSha256:binding.candidateSourceSha256,
    baselineSourceSha256:binding.baselineSourceSha256,protocolSha256:binding.protocolSha256,casesSha256:binding.casesSha256}))
    if(selection[key]!==expected)throw Error(`Frozen selection ${key} changed`);
  if(stable(selection.sourceSha256)!==stable(scriptHashes()))throw Error("Benchmark/oracle/preparation sources changed after selection");
  const expectedOptions={restarts:24,maxCandidateTrials:20,qualityCandidates:args.qualityCandidates,seeds:SEEDS};
  if(stable(selection.options)!==stable(expectedOptions))throw Error("Requested options differ from the development-selected profile");
  const comparisonPath=insideRoot(args.developmentComparison||path.join(DIRECTORY,"development/comparison.json"));
  if(shaFile(comparisonPath)!==selection.developmentComparisonSha256)throw Error("Frozen development comparison bytes changed");
  const comparison=loadJSON(comparisonPath);
  if(comparison.partition!=="development"||comparison.candidateSourceSha256!==binding.candidateSourceSha256||comparison.protocolSha256!==binding.protocolSha256||comparison.casesSha256!==binding.casesSha256||comparison.baselineSourceSha256!==binding.baselineSourceSha256||stable(comparison.options)!==stable(expectedOptions))
    throw Error("Development comparison does not measure this candidate/profile/input set");
  if(stable(comparison.sourceSha256)!==stable(selection.sourceSha256)||comparison.clippingRuntimeSha256!==binding.clippingRuntimeSha256)
    throw Error("Development script/dependency sources differ from the selected experiment");
  for(const method of ["baseline","candidate"]) {
    const measured=comparison.methodResults?.[method];
    if(!measured||shaFile(insideRoot(path.join(ROOT,measured.path)))!==measured.sha256)
      throw Error("Development raw result bytes changed after review");
  }
  if(comparison.baselineInstrumentationEquivalence?.allPassed!==true)
    throw Error("Development baseline counter equivalence was not verified");
  return {selectionSha256:shaFile(file),selectionPath:relative(file),developmentComparisonSha256:shaFile(comparisonPath),developmentComparisonPath:relative(comparisonPath)};
}

function makeInput(record,qualityCandidates) {
  if(!record.plan||!Array.isArray(record.furniture)||!Number.isFinite(record.calibration?.pixelsPerMeter)||record.calibration.pixelsPerMeter<=0)
    throw Error(`Case ${record.id} has no valid fixed plan/furniture/calibration`);
  return clone({plan:record.plan,furniture:record.furniture,ppm:record.calibration.pixelsPerMeter,
    options:{...record.options,seed:0,restarts:24,maxCandidateTrials:20,qualityCandidates,
      walkwayM:record.options?.walkwayM??.5,requirements:record.requirements??record.options?.requirements??""}});
}

async function main(argv=process.argv.slice(2)) {
  const args=parseArguments(argv);
  if(args.help) {
    console.log("Usage: node scripts/compare_arrangements.cjs --partition development|holdout --output-dir NEW_DIRECTORY\n"+
      "  [--protocol FILE] [--cases FILE] [--quality-candidates 4]\n"+
      "  Holdout also requires --confirm-holdout --selection FILE\n"+
      "  [--development-comparison FILE]. No result files are overwritten.\n"+
      "Fixed seeds 2039/2040/2041, 24 restarts, 20 candidate trials, 15s per worker.\n"+
      "Runtime excludes worker startup; separate baseline counter calls are not timed as method runtime.");return;
  }
  if(!args.outputDir)throw Error("Choose a new explicit --output-dir; existing results cannot be overwritten");
  for(const key of ["protocol","cases","baseline","candidate"])args[key]=insideRoot(args[key]);
  const protocol=loadJSON(args.protocol),caseFile=loadJSON(args.cases);
  if(!protocol||typeof protocol!=="object"||!Array.isArray(caseFile.cases))throw Error("Protocol and cases JSON are required");
  const binding={protocolSha256:shaFile(args.protocol),casesSha256:shaFile(args.cases),
    baselineSourceSha256:shaFile(args.baseline),candidateSourceSha256:shaFile(args.candidate),
    clippingRuntimeSha256:shaFile(path.join(ROOT,"dist/vendor/polygon-clipping.umd.min.js"))};
  if(binding.baselineSourceSha256!==BASELINE_SHA)throw Error("Historical baseline bytes differ from the frozen f7f508c snapshot");
  const records=caseFile.cases.filter(record=>record.partition===args.partition);
  if(records.length!==(args.partition==="development"?8:10))throw Error("Expected exactly 8 development or 10 holdout cases");
  if(new Set(records.map(record=>record.id)).size!==records.length)throw Error("Case IDs must be unique");
  const options={restarts:24,maxCandidateTrials:20,qualityCandidates:args.qualityCandidates,seeds:SEEDS};
  const selectionBinding=args.partition==="holdout"?validateSelection(args,binding):null;
  const outputDir=insideRoot(args.outputDir);
  if(fs.existsSync(outputDir))throw Error("Output directory already exists; choose a new explicit directory/profile");
  // Preflight every source anchor before any timed call. Failed instrumentation
  // is reported as unavailable rather than inventing or estimating work counts.
  let instrumentation=null,instrumentationError=null;
  try{instrumentation=instrumentBaseline(fs.readFileSync(args.baseline,"utf8"));}
  catch(error){instrumentationError=String(error.message);}
  const startedAtUtc=new Date().toISOString(),sources=scriptHashes();
  const prepared=records.map(record=>({record,input:makeInput(record,args.qualityCandidates)}));
  fs.mkdirSync(outputDir,{recursive:true});
  const journal=path.join(outputDir,"runs.ndjson");fs.writeFileSync(journal,"",{flag:"wx"});
  const reports={baseline:[],candidate:[]};
  const equivalence=[];
  let sequence=0;
  for(const {record,input} of prepared)for(const seed of SEEDS) {
    const sameInput=clone(input);sameInput.options.seed=seed;
    const inputSha256=sha(stable(sameInput)),caseSha256=sha(stable(record));
    const order=sequence++%2?["candidate","baseline"]:["baseline","candidate"];
    const pair={};
    for(let orderIndex=0;orderIndex<order.length;orderIndex++) {
      const method=order[orderIndex],filename=args[method],sourceSha256=binding[method+"SourceSha256"];
      const call=await callWorker(filename,sourceSha256,sameInput);
      pair[method]={caseId:record.id,seed,method,armOrder:order,orderIndex,inputSha256,caseSha256,
        sourceSha256,options:clone(sameInput.options),runtimeMs:call.runtimeMs,timedOut:!!call.timedOut,
        status:call.ok?"ok":call.timedOut?"timeout":"error",error:call.error??null,
        work:method==="candidate"&&call.ok?call.work:normalizeWork(null),rawWork:method==="candidate"&&call.ok?call.rawWork:null,
        result:call.result??null,resultSha256:call.ok?sha(stable(call.result)):null};
    }
    const baseline=pair.baseline;
    if(instrumentation&&baseline.status==="ok") {
      const measured=await callWorker(args.baseline,binding.baselineSourceSha256,sameInput,true);
      const identical=measured.ok?stable(measured.result)===stable(baseline.result):null;
      const verified=args.partition==="development"?identical:null;
      baseline.counterExecution={status:measured.ok?"ok":measured.timedOut?"timeout":"error",
        timedOut:!!measured.timedOut,runtimeMs:measured.runtimeMs,error:measured.error??null,
        instrumentation:measured.instrumentation??null,
        resultSha256:measured.ok?sha(stable(measured.result)):null,
        outputEquivalentOnDevelopment:verified,
        scope:"Separate isolated in-memory instrumented CommonJS call; excluded from method runtime. Holdout equivalence was not used for selection."};
      if(measured.ok&&(args.partition!=="development"||identical)) {
        baseline.work=measured.work;baseline.rawWork=measured.rawWork;
      }
      if(args.partition==="development")equivalence.push({caseId:record.id,seed,passed:verified===true});
    } else {
      baseline.counterExecution={status:"unavailable",error:instrumentationError||"Timed baseline call failed",outputEquivalentOnDevelopment:null};
      if(args.partition==="development")equivalence.push({caseId:record.id,seed,passed:false});
    }
    for(const method of ["baseline","candidate"]) {
      reports[method].push(pair[method]);fs.appendFileSync(journal,JSON.stringify(pair[method])+"\n");
    }
    console.log(JSON.stringify({caseId:record.id,seed,order,methods:Object.fromEntries(Object.entries(pair).map(([method,run])=>[method,{status:run.status,runtimeMs:run.runtimeMs,work:run.work,counterEquivalent:run.counterExecution?.outputEquivalentOnDevelopment??null}]))}));
  }
  // Detect mid-run edits; the partial journal remains reviewable but cannot be
  // mistaken for a complete source-stable comparison.
  if(shaFile(args.protocol)!==binding.protocolSha256||shaFile(args.cases)!==binding.casesSha256||shaFile(args.baseline)!==binding.baselineSourceSha256||shaFile(args.candidate)!==binding.candidateSourceSha256||shaFile(path.join(ROOT,"dist/vendor/polygon-clipping.umd.min.js"))!==binding.clippingRuntimeSha256||stable(scriptHashes())!==stable(sources))
    throw Error("Benchmark sources/inputs changed during execution; partial journal retained, no final report written");
  const common={schemaVersion:1,partition:args.partition,startedAtUtc,finishedAtUtc:new Date().toISOString(),
    ...binding,protocolPath:relative(args.protocol),casesPath:relative(args.cases),sourceSha256:sources,
    sourceHashFormat:"Optimizer/protocol/cases are exact file bytes; bound scripts use canonical LF",
    sourcePlanManifestSha256:caseFile.sourcePlanManifestSha256??null,options,
    caseCount:records.length,runCountPerMethod:records.length*SEEDS.length,selection:selectionBinding,
    environment:{node:process.version,platform:process.platform,arch:process.arch},
    timeout:{workerWallMs:TIMEOUT_MS,scope:"Per call including startup/transfer; a timeout is a bounded-run outcome, not proof of infeasibility"},
    timing:{scope:"Original source optimize call only, after module load and input clone; worker startup, message transfer and separate instrumented CommonJS counter calls excluded",armOrder:"Sequential, alternating baseline/candidate per case×seed; no parallel optimization calls",warmup:"None; one fresh worker per call for both arms"},
    workCounterSemantics:{gridBuilds:"makeGrid entries",candidateProbes:"sampled pose feasibility probes",viableCandidates:"geometry-valid sampled poses",candidateTrials:"candidate navigation trials",validateCalls:"validate entries",navigationCalls:"navigate entries including cache hits",cacheHits:"navigation cache returns; candidate native navigationCacheHits is normalized",bfsExpansions:"queue pops in connected components and multi-source/shortest route BFS"},
    workScope:"Baseline counters are exact anchor-patched lexical counters in a separate isolated in-memory instrumented CommonJS call; candidate counters are native result.work. Null means unavailable. Baseline instrumentation preserves branches, candidate lists, random calls and loop bounds.",
    instrumentation:{available:!!instrumentation,compilation:"Native in-memory CommonJS function with lexical counters",error:instrumentationError,patches:instrumentation?.patches??[],instrumentedSourceSha256:instrumentation?.instrumentedSourceSha256??null},
    baselineInstrumentationEquivalence:{partition:"development",checked:equivalence.length,allPassed:args.partition==="development"?equivalence.length===records.length*SEEDS.length&&equivalence.every(run=>run.passed):null,runs:equivalence},
    limits:["No neural inference is run by this script; actual plans are already calculated polygons.","Actual floorplan scale is an explicit benchmark assumption, not ground truth.","Equal restart/trial ceilings do not imply equal work; candidate selects among several feasible trials while baseline stops at its first feasible trial.","Scores differ across versions and are not compared as common quality measurements; use the separate fixed-reference GEOS oracle."]};
  for(const method of ["baseline","candidate"])fs.writeFileSync(path.join(outputDir,method+".json"),jsonBytes({...common,method,runs:reports[method]}),{flag:"wx"});
  const comparison={...common,methodResults:Object.fromEntries(["baseline","candidate"].map(method=>[method,{path:relative(path.join(outputDir,method+".json")),sha256:shaFile(path.join(outputDir,method+".json")),runs:reports[method].length,timeouts:reports[method].filter(run=>run.timedOut).length,errors:reports[method].filter(run=>run.status==="error").length}])),
    journalSha256:shaFile(journal)};
  fs.writeFileSync(path.join(outputDir,"comparison.json"),jsonBytes(comparison),{flag:"wx"});
  console.log(JSON.stringify({partition:args.partition,outputDir:relative(outputDir),caseCount:records.length,baselineInstrumentationEquivalence:comparison.baselineInstrumentationEquivalence.allPassed,methods:comparison.methodResults},null,2));
}

if(!isMainThread) {
  try{runWorker();}catch(error){parentPort.postMessage({ok:false,timedOut:false,runtimeMs:null,result:null,error:String(error.stack||error)});}
} else if(require.main===module)main().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
module.exports={instrumentBaseline,normalizeWork,parseArguments,stable,validateSelection,makeInput,callWorker};
