/* Reproduce the browser encoder on the fixed real DogFaceNet selection in Node.
 * Uses the same pure-JS TensorFlow.js version and exact bundled weights.
 * Install developer-only tools with npm install --prefix .cache/browser-tools
 * @tensorflow/tfjs@4.22.0 jpeg-js@0.4.4. End users need no npm packages.
 */
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname,"..");
const tf = require(path.join(root,".cache/browser-tools/node_modules/@tensorflow/tfjs"));
const jpeg = require(path.join(root,".cache/browser-tools/node_modules/jpeg-js"));
const {performance} = require("node:perf_hooks");
const crypto = require("node:crypto");
globalThis.tf = tf;
const model = JSON.parse(fs.readFileSync(path.join(root,"dist/browser-model/model.json")));
const specs = model.weightsManifest.flatMap(group => group.weights);
const weights = Buffer.concat(model.weightsManifest.flatMap(group => group.paths.map(p=>fs.readFileSync(path.join(root,"dist/browser-model",p)))));
globalThis.FIELDWORK_BROWSER_MODEL = {topology:model.modelTopology,specs,weights:weights.toString("base64")};
const BrowserDog = require(path.join(root,"dist/browser-dog.js"));
const read = file => JSON.parse(fs.readFileSync(path.join(root,"dog_backend/.cache",file),"utf8"));
function evaluate(gallery,queries) {
  let h1=0,h5=0;
  const rows=queries.map(query=>{
    const ranked=gallery.map(candidate=>({id:candidate.id,identity:candidate.identity,
      score:candidate.embedding.reduce((sum,x,i)=>sum+x*query.embedding[i],0)})).sort((a,b)=>b.score-a.score);
    const seen = new Set();
    const unique=ranked.filter(x=>{if(seen.has(x.identity))return false; seen.add(x.identity);return true;});
    const hit1=unique[0].identity===query.identity,hit5=unique.slice(0,5).some(x=>x.identity===query.identity);
    h1+=hit1;h5+=hit5;
    return {query:query.id,identity:query.identity,hit1,hit5,top:unique.slice(0,5)};
  });
  return {query_count:queries.length,gallery_photo_count:gallery.length,correct_at_1:h1,correct_at_5:h5,
    recall_at_1:h1/queries.length,recall_at_5:h5/queries.length,rows};
}
(async()=>{
  await tf.setBackend("cpu");
  const gallery=read("gallery.json"),queries=read("queries.json");
  const started=performance.now();
  await BrowserDog.model();
  const encoded=[];
  for (const [i,record] of [...gallery,...queries].entries()) {
    const bytes=fs.readFileSync(path.join(root,"dog_backend",record.path));
    const decoded=jpeg.decode(bytes,{useTArray:true});
    const input=tf.tidy(()=>tf.tensor3d(decoded.data,[decoded.height,decoded.width,4],"int32").slice([0,0,0],[-1,-1,3]));
    const embedding=await BrowserDog.embed(input);input.dispose();
    const {path:localPath,pixel_hash,...publicRecord}=record;
    encoded.push({...publicRecord,embedding:embedding.map(x=>Math.round(x*1e7)/1e7)});
    if(i%25===0)process.stdout.write(`Encoded ${i+1}/${gallery.length+queries.length}\n`);
  }
  const output={model:"Google MobileNetV1 alpha0.25 / ImageNet / TensorFlow.js4.22.0",dimensions:256,
    preprocessing:"RGB bilinear resize224x224 alignCorners=false, /127.5-1, global_average_pooling2d_1, L2 normalization",
    gallery:encoded.slice(0,gallery.length),queries:encoded.slice(gallery.length),
    evaluation:{...evaluate(encoded.slice(0,gallery.length),encoded.slice(gallery.length)),
      elapsed_seconds:Math.round((performance.now()-started)/1000*1000)/1000,
      backend:"TensorFlow.js4.22.0 pureJavaScript CPU / Node24",measured_at:new Date().toISOString(),
      protocol:"Original seed2026 DogFaceNet80 identities/226 gallery/80 queries; each query has a matching gallery identity. General image encoder, not dog identity model; no unknown calibration."},
    source:"https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json",
    weights_sha256:crypto.createHash("sha256").update(weights).digest("hex")};
  fs.writeFileSync(path.join(root,"dist/data/browser_dog_gallery.json"),JSON.stringify(output));
  fs.writeFileSync(path.join(root,"dist/data/browser_dog_evaluation.json"),JSON.stringify({...output.evaluation,model:output.model,preprocessing:output.preprocessing},null,2));
  process.stdout.write(JSON.stringify({...output.evaluation,rows:undefined},null,2)+"\n");
})().catch(error=>{console.error(error);process.exitCode=1;});
