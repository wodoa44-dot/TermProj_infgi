/* Offline real-model smoke test of the shipped browser engine and gallery. */
"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const root=path.resolve(__dirname,"..");
const tf=require(path.join(root,".cache/browser-tools/node_modules/@tensorflow/tfjs"));
const jpeg=require(path.join(root,".cache/browser-tools/node_modules/jpeg-js"));
const load=p=>JSON.parse(fs.readFileSync(path.join(root,p),"utf8"));
const manifest=load("dist/browser-model/model.json"),provenance=load("dist/browser-model/provenance.json");
for(const file of provenance.files) {
  assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(root,"dist/browser-model",file.path))).digest("hex"),file.sha256);
}
const weights=Buffer.concat(manifest.weightsManifest.flatMap(g=>g.paths.map(p=>fs.readFileSync(path.join(root,"dist/browser-model",p)))));
globalThis.tf=tf;
globalThis.FIELDWORK_BROWSER_MODEL={topology:manifest.modelTopology,specs:manifest.weightsManifest.flatMap(g=>g.weights),weights:weights.toString("base64")};
globalThis.FIELDWORK_BROWSER_GALLERY=load("dist/data/browser_dog_gallery.json");
globalThis.fetch=()=>{throw new Error("Offline test must not make network requests");};
const BrowserDog=require(path.join(root,"dist/browser-dog.js"));
(async()=>{
  await tf.setBackend("cpu");
  const data=globalThis.FIELDWORK_BROWSER_GALLERY;
  assert.equal(data.gallery.length,226);assert.equal(data.queries.length,80);
  const ids=new Set(data.gallery.map(x=>x.id));
  assert(data.queries.every(x=>!ids.has(x.id)));
  const records=[...data.gallery,...data.queries];
  assert(records.every(x=>x.embedding.length===256&&Math.abs(Math.hypot(...x.embedding)-1)<1e-5));
  for(const item of records)assert(fs.existsSync(path.join(root,"dist",item.image)),`Missing shipped real photo ${item.image}`);
  const sample=data.queries[0],raw=jpeg.decode(fs.readFileSync(path.join(root,"dist",sample.image)),{useTArray:true});
  const tensor=tf.tidy(()=>tf.tensor3d(raw.data,[raw.height,raw.width,4],"int32").slice([0,0,0],[-1,-1,3]));
  const embedding=await BrowserDog.embed(tensor);
  assert(embedding.every((value,i)=>Math.abs(value-sample.embedding[i])<1e-6));
  const result=await BrowserDog.search(tensor,5);tensor.dispose();
  const measured=load("dist/data/browser_dog_evaluation.json").rows[0];
  assert.equal(result.model.status,"browser_live");assert.equal(result.no_match_calibrated,false);
  assert.equal(result.scores.length,5);assert.equal(result.scores[0].identity,measured.top[0].identity);
  assert.equal(new Set(result.scores.map(x=>x.identity)).size,5);
  console.log("PASS: official model hashes,306 real photos,80-query manifest,real offline inference and ranked candidates");
})().catch(error=>{console.error(error);process.exitCode=1;});
