"""Build a self-contained, honest perception-ablation report from actual runs."""
import base64
from datetime import datetime, timezone
import io
import json
import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
from .study import ROOT, WORK, STUDY, OUTPUT, read, write, sha, protocol

LABELS = {
 "cnn_pretrained":"CNN only / official heads",
 "cnn_trained":"CNN only / trained heads",
 "hawp_pretrained":"HAWP only / official dense heads",
 "hawp_trained":"HAWP only / trained dense heads",
 "hawp_sparse_pretrained":"HAWP only / official full sparse path*",
 "hawp_sparse_trained":"HAWP only / adapted full sparse path*",
 "fusion_trained":"CNN + HAWP + Gate / matched selection",
 "pretrained":"Original CNN anchor / raw reference",
 "v1_joint":"Preserved v1 Joint / raw reference",
 "data_aligned":"v2 data-aligned control / raw reference",
 "anchored":"Current v2 anchored / raw reference",
}


def encode(image, kind="PNG"):
    stream=io.BytesIO()
    image.save(stream,format=kind,**({"quality":90} if kind=="JPEG" else {"compress_level":9}))
    return "data:image/"+("jpeg" if kind=="JPEG" else "png")+";base64,"+base64.b64encode(stream.getvalue()).decode()


def mask_image(mask):
    pixels=np.full((*mask.shape,4),255,dtype=np.uint8)
    pixels[:,:,3]=mask.astype(np.uint8)*255
    return encode(Image.fromarray(pixels))


def representations(mask):
    return {"native":mask_image(mask),"centerline":mask_image(skeletonize(mask.astype(bool)))}


def build():
    config=protocol()
    result=read(STUDY/"results.json")
    selection=read(STUDY/"selection.json")
    sparse=read(STUDY/"sparse_results.json")
    if sparse["baseResultsSha256"]!=sha(STUDY/"results.json"):
        raise ValueError("Changed primary report")
    for group,extra in sparse["groups"].items():
        result["groups"][group]["aggregate"].update(extra["aggregate"])
        result["groups"][group]["paired"].update(extra["paired"])
        by_id={row["id"]:row["arms"] for row in extra["rows"]}
        for row in result["groups"][group]["rows"]:
            row["arms"].update(by_id[row["id"]])
    if result["protocolSha256"]!=sha(STUDY/"protocol.json") or result["selectionSha256"]!=sha(STUDY/"selection.json"):
        raise ValueError("Changed report binding")
    images=[]
    groups={}
    for group,record in result["groups"].items():
        groups[group]={"aggregate":record["aggregate"],"paired":record["paired"]}
        for row in record["rows"]:
            image_path=WORK/row["imagePath"]
            if sha(image_path)!=row["imageSha256"]:raise ValueError("Changed scan")
            height,width=row["workSize"]
            source=Image.open(image_path).convert("RGB").resize((width,height),Image.Resampling.LANCZOS)
            with np.load(OUTPUT/group/(row["id"]+"_truth.npz"),allow_pickle=False) as values:
                truth=representations(values["structure"])
            predictions={}
            for arm in row["arms"]:
                with np.load(OUTPUT/group/(row["id"]+"_"+arm+".npz"),allow_pickle=False) as values:
                    predictions[arm]=representations(values["structure"])
            images.append({"id":row["id"],"group":group,"width":width,"height":height,
                "source":encode(source,"JPEG"),"truth":truth,"predictions":predictions,
                "metrics":{arm:{key:value.get(key) for key in ("centerline","junction","wallIoU","heatmapJunctionF1")}
                           for arm,value in row["arms"].items()}})
    training={arm:read(STUDY/(arm+"_training.json")) for arm in ("cnn_only","hawp_only","fusion")}
    historical={name:group["aggregate"] for name,group in result["historicalDecodedResults"]["groups"].items()}
    data={"labels":LABELS,"groups":groups,"images":images,"training":training,
          "protocol":config,"selection":selection,"historical":historical,
          "generated":result["generatedAtUtc"],
          "nativeAudit":read(STUDY/"runtime_validation.json")["confidenceAudit"]}
    payload=json.dumps(data,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c")
    page=TEMPLATE.replace("__DATA__",payload)
    target=ROOT/"ModelAblation.html"
    target.write_text(page)
    metadata={"builtAtUtc":datetime.now(timezone.utc).isoformat(),"page":"ModelAblation.html",
              "sha256":sha(target),"bytes":target.stat().st_size,"caseCount":len(images),"armCount":len(LABELS),
              "externalRuntimeResources":False,"liveInference":False,"defaultPlannerChanged":False,
              "resultsSha256":sha(STUDY/"results.json"),"builderSha256":sha(__file__)}
    write(STUDY/"report_build.json",metadata)
    print(metadata)


TEMPLATE=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Room Planner | Single-model Training Ablation</title>
<style>
:root{--ink:#17382f;--muted:#5d716b;--paper:#f4f5ef;--line:#d7e0d8;--accent:#15745b;--pink:#d82a80;--blue:#188bca}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,sans-serif}a{color:var(--accent)}.shell{display:grid;grid-template-columns:260px minmax(0,1fr);max-width:1650px;margin:auto}aside{height:100vh;position:sticky;top:0;overflow-y:auto;overscroll-behavior:contain;padding:28px 22px;border-right:1px solid var(--line);background:#eaf0e8}main{padding:40px clamp(20px,4vw,65px);min-width:0}h1{font-size:clamp(30px,4vw,48px);line-height:1.13;letter-spacing:-.035em;margin:12px 0 20px;max-width:880px}h2{font-size:25px;margin:0 0 16px}h3{margin:0 0 12px;font-size:17px}.eyebrow{font-size:11px;letter-spacing:.13em;text-transform:uppercase;font-weight:800;color:var(--accent)}.lede{max-width:870px;font-size:17px;color:var(--muted)}section{margin:34px 0}.panel{background:white;border:1px solid var(--line);border-radius:16px;padding:24px}.note{border-left:3px solid var(--accent);padding:12px 16px;background:#e8f1e9;color:#314f43}.warning{background:#fff2dc;border-color:#c58c20}.small{font-size:12px;color:var(--muted)}.pill{display:inline-block;border:1px solid #a7bfb0;border-radius:99px;padding:4px 10px;font-size:11px;margin:0 6px 6px 0}label{font-weight:650;display:block;margin:20px 0 7px}select,input[type=range]{width:100%}select,button{font:inherit;border:1px solid #becfc3;border-radius:8px;background:white;padding:9px;color:var(--ink)}button{cursor:pointer}button.active{background:var(--ink);color:white}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}th{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}td,th{padding:12px 10px;border-bottom:1px solid #e4eae3}td.number{font-variant-numeric:tabular-nums}tr.selected{background:#eaf3ec}tr[data-arm]{cursor:pointer}tr[data-arm]:hover{background:#f1f7f0}.scorecards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.card{background:#fff;border:1px solid var(--line);padding:20px;border-radius:12px}.card strong{font-size:27px;display:block;line-height:1.3}.card span{font-size:12px;color:var(--muted)}canvas{width:100%;height:auto;display:block;background:#fff;border-radius:9px}#viewer{max-height:650px;object-fit:contain;cursor:crosshair}.legend{display:flex;flex-wrap:wrap;gap:18px;margin:12px 0;font-size:12px}.dot{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:5px}.metrics{display:flex;flex-wrap:wrap;gap:16px;font-size:13px}.protocol{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.protocol div{padding:15px;background:#f3f6f0;border-radius:9px}.protocol strong{display:block}.limits li{margin:9px 0}.nav a{display:block;margin:9px 0;text-decoration:none}.offline{font-size:11px;margin-top:24px;color:#456356}#viewer-status{min-height:24px}.curve-legend{font-size:12px;display:flex;gap:16px;flex-wrap:wrap}code{font-size:.88em}footer{padding-top:24px;border-top:1px solid var(--line)}@media(max-width:950px){.shell{grid-template-columns:210px minmax(0,1fr)}aside{padding:22px 14px}.scorecards,.protocol{grid-template-columns:1fr}.panel{padding:16px}}@media(max-width:650px){.shell{display:block}aside{position:relative;height:auto;max-height:65vh;border-right:0;border-bottom:1px solid var(--line)}main{padding:25px 14px}h1{font-size:32px}}
</style></head><body><div class="shell">
<aside><div class="eyebrow">Room Planner / Evidence</div><h3 style="margin-top:12px">Training ablation</h3><p class="small">Compare one model at a time. All displayed predictions come from actual pretrained or fine-tuned models.</p>
<label for="cohort">Evaluation group</label><select id="cohort"><option value="fixedTest20">Fixed test20 · reused benchmark</option><option value="diagnostic3">Original3 · diagnostic only</option></select>
<label for="case">Floorplan</label><select id="case"></select>
<label for="arm">Prediction</label><select id="arm"></select>
<label for="representation">Representation</label><select id="representation"><option value="centerline">Common centerlines</option><option value="native">Native output mask</option></select>
<label for="view">View</label><select id="view"><option value="overlay">Image + truth + prediction</option><option value="difference">Matched / extra / missing</option><option value="prediction">Prediction only</option><option value="truth">Ground truth only</option></select>
<label for="opacity">Overlay opacity</label><input id="opacity" type="range" min=".2" max="1" step=".05" value=".8">
<nav class="nav" style="margin-top:28px"><a href="#comparison">Common comparison</a><a href="#visual">Inspect predictions</a><a href="#training">Learning evidence</a><a href="#historical">Preserved results</a><a href="#protocol">Protocol & limits</a><a href="RoomPlannerAdapted.html">Open current planner ↗</a></nav>
<p class="offline">Self-contained report<br>No account or downloads required<br>Precomputed inference, not a live model</p></aside>
<main><div class="eyebrow">EF2039 / AI Model to User Application</div><h1>Does each model help<br>when trained on its own?</h1>
<div><span class="pill">Strict CNN-only</span><span class="pill">Strict HAWP-only</span><span class="pill">Official pretrained weights</span><span class="pill">Existing models preserved</span></div>
<p class="lede">The CNN-only model has no HAWP or Gate. The HAWP-only model has no CNN features, semantic masks or anchors. A new fusion control shares the same validation selection rule.</p>
<p class="note">This experiment evaluates <strong>floorplan perception</strong>. Furniture layout search is unchanged and is not trained here.</p>
<div class="scorecards" id="cards"></div>
<section class="panel" id="comparison"><h2>Common structural comparison</h2><p id="scope" class="small"></p><p class="small">Same scans, work grid, skeletonizer and one-to-one matching. Main tolerance: 1% of the work-image diagonal. Scores are percentages. Click a model row to inspect it.</p><div class="tablewrap"><table><thead><tr><th>Model</th><th>Centerline F1</th><th>Skeleton junction F1</th><th>Wall IoU</th><th>Heatmap junction F1*</th></tr></thead><tbody id="common-rows"></tbody></table></div>
<p class="small">Heatmap junction F1 is a separate head diagnostic, not checkpoint selection. HAWP predicts lines, not wall area: its Wall IoU is N/A, never zero. Raw outputs here do not use the graph-guarded decoder. * Full HAWP sparse paths are an exploratory inference-path addendum: original HAT → EPD LOIAlign → MLP verifier, score threshold0.05, no further training or selection.</p><p class="note warning"><strong>A limitation exposed by this ablation:</strong> skeleton-junction F1 measures the geometry, not the neural junction heatmap directly. Direct heatmap F1 regresses after training and is zero for the current v2 and new fusion control at the fixed0.5 threshold. Those fixed-protocol detection failures are retained. The supplemental native-grid audit below separates probability-resampling effects; improved geometry does not prove improved junction-head detection.</p></section>
<section class="panel" id="visual"><h2>Inspect the actual predictions</h2><p id="viewer-title"></p><div class="metrics" id="case-metrics"></div><p class="small">Native view shows wall areas for CNN-based methods and a line raster for HAWP. Centerline view applies the same skeletonizer to both. Scans are resized only for display.</p>
<canvas id="viewer" width="768" height="650" aria-label="Ground truth and model prediction comparison"></canvas><div class="legend"><span><i class="dot" style="background:#119ec2"></i>Ground truth / missing</span><span><i class="dot" style="background:#d82a80"></i>Prediction / extra</span><span><i class="dot" style="background:#2c9b66"></i>Matched pixels in difference view</span></div><p id="viewer-status" class="small" aria-live="polite"></p></section>
<section class="panel" id="training"><h2>What was actually trained?</h2><div class="tablewrap"><table><thead><tr><th>New arm</th><th>Native parameters</th><th>Gate parameters</th><th>Native steps executed</th><th>Selected epoch</th><th>Native weight change |Δ|</th></tr></thead><tbody id="training-rows"></tbody></table></div>
<p class="small">Original backbones stay frozen. Every present native head receives 8 × 64 = 512 optimizer steps. Fusion additionally receives 12 Gate-only warmup epochs. Final checkpoints come from native/joint epochs, not warmup. Retained weights correspond to the selected epoch; later executed updates are discarded.</p><h3 style="margin-top:25px">Validation score during native-head training</h3><canvas id="curves" width="1000" height="280"></canvas><div class="curve-legend"><span style="color:#15745b">● CNN only</span><span style="color:#bd7533">● HAWP only</span><span style="color:#7054a3">● CNN + HAWP + Gate</span><span>Outlined point = selected epoch</span></div></section>
<section class="panel"><h2>Paired differences</h2><p class="small">Differences are percentage points on the selected evaluation group. Intervals are descriptive paired bootstrap 95% percentile intervals (2,000 draws), not a population guarantee.</p><div class="tablewrap"><table><thead><tr><th>Comparison</th><th>Centerline Δ [95% interval]</th><th>Wins / ties / losses</th><th>Junction Δ [95% interval]</th></tr></thead><tbody id="paired-rows"></tbody></table></div></section>
<section class="panel"><h2>Direct junction detection: resolution audit</h2><p class="small">Exploratory diagnostic on fixed test20 only; not used for checkpoint selection. The original metric resamples probabilities to128-square before NMS. The native-grid check applies3-pixel NMS before coordinate conversion, without resampling probabilities. Threshold0.5 and matching tolerance stay fixed. Compare before/after within a model; native grid sizes differ.</p><div class="tablewrap"><table><thead><tr><th>Model</th><th>Original128-grid F1</th><th>Native-grid F1</th><th>Cases with no native detection</th></tr></thead><tbody id="native-audit-rows"></tbody></table></div><p class="small">Resampling contributes to zero detections, but does not fully explain the drop: native-grid results also regress. No threshold was tuned to improve these test scores.</p></section>
<section class="panel" id="historical"><h2>Preserved published end-to-end results</h2><p class="small">These original results use the graph-guarded decoder and original checkpoint selection. They remain unchanged and are kept separate from the common raw comparison above.</p><div class="tablewrap"><table><thead><tr><th>Historical model</th><th>Wall IoU</th><th>Centerline F1</th><th>Skeleton junction F1</th></tr></thead><tbody id="historical-rows"></tbody></table></div></section>
<section class="panel" id="protocol"><h2>Protocol and practical limits</h2><div class="protocol"><div><strong>64 / 16 / 20</strong>Same train / validation / reused test identities</div><div><strong>Official initialization</strong>Each new arm starts independently</div><div><strong>Seed 2039</strong>Same native minibatch order and learning rate</div></div>
<p>Checkpoint selection uses validation only: <code>0.6 × centerline F1 + 0.4 × skeleton-junction F1</code>. Prediction thresholds are fixed at 0.5. Earlier epochs win exact ties.</p><p class="note warning">The fixed test20 already had historical results. It is a reused benchmark, not a newly unseen test. The original3 examples are diagnostic development images.</p><ul class="limits" id="limits"></ul>
<p>HAWP-only preserves its native line and binary-junction tasks. It is not supplied with CNN wall thickness, door masks, room labels or semantic anchors. Native supervision differs by output type; model size, pretraining and the extra Gate budget also differ. These results do not isolate Gate alone.</p>
<p><a href="docs/single_model_ablation/protocol.json">Frozen protocol</a> · <a href="docs/single_model_ablation/results.json">Actual measurement records</a> · <a href="docs/single_model_ablation/selection.json">Selected checkpoints & weight hashes</a> · <a href="docs/single_model_ablation/RUNNING.md">Reproduction commands</a></p>
</section><footer><p class="small" id="generated"></p><a href="https://github.com/wodoa44-dot/TermProj_infgi">Public source repository ↗</a></footer></main></div>
<script id="report-data" type="application/json">__DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("report-data").textContent),el=id=>document.getElementById(id),pct=x=>x==null?"N/A":(100*x).toFixed(2),pp=x=>(x>=0?"+":"")+(100*x).toFixed(2),num=x=>Number(x).toLocaleString("en-US"),keys=Object.keys(D.labels);
let paintVersion=0;const cache=new Map();
for(const arm of keys){const o=document.createElement("option");o.value=arm;o.textContent=D.labels[arm];el("arm").append(o);}el("arm").value="fusion_trained";
function cell(row,text,cls){const td=document.createElement("td");td.textContent=text;if(cls)td.className=cls;row.append(td);return td;}
function image(src){if(!cache.has(src))cache.set(src,new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=reject;img.src=src;}));return cache.get(src);}
function tinted(img,color){const c=document.createElement("canvas");c.width=img.naturalWidth;c.height=img.naturalHeight;const x=c.getContext("2d");x.drawImage(img,0,0);x.globalCompositeOperation="source-in";x.fillStyle=color;x.fillRect(0,0,c.width,c.height);return c;}
function current(){return D.images.find(s=>s.id===el("case").value&&s.group===el("cohort").value);}
function interval(v){return v?pp(v.difference)+" ["+v.pairedBootstrap95.map(pp).join(", ")+"]":"N/A";}
function tables(){
 const cohort=el("cohort").value,group=D.groups[cohort];el("scope").textContent=cohort==="fixedTest20"?"20 fixed test identities, reused from the earlier evaluation. No new test-based checkpoint selection.":"3 previously observed original scans. Diagnostic only; not an unseen test.";
 el("common-rows").replaceChildren();for(const arm of keys){const r=document.createElement("tr");r.dataset.arm=arm;r.classList.toggle("selected",arm===el("arm").value);cell(r,D.labels[arm]);for(const key of ["centerline","junction","wallIoU","heatmapJunctionF1"])cell(r,pct(group.aggregate[arm][key]),"number");r.onclick=()=>{el("arm").value=arm;tables();paint();};el("common-rows").append(r);}
 el("cards").replaceChildren();for(const arm of ["cnn_trained","hawp_trained","fusion_trained"]){const c=document.createElement("div");c.className="card";const small=document.createElement("span");small.textContent=D.labels[arm];const strong=document.createElement("strong");strong.textContent=pct(group.aggregate[arm].centerline)+"%";const note=document.createElement("span");note.textContent="Common centerline F1";c.append(small,strong,note);el("cards").append(c);}
 el("paired-rows").replaceChildren();for(const [key,v]of Object.entries(group.paired)){const [a,b]=key.split("_vs_"),r=document.createElement("tr");cell(r,D.labels[a]+" − "+D.labels[b]);cell(r,interval(v.centerline));cell(r,v.centerline?[v.centerline.wins,v.centerline.ties,v.centerline.losses].join(" / "):"N/A");cell(r,interval(v.junction));el("paired-rows").append(r);}
 el("historical-rows").replaceChildren();const historical=D.historical[cohort==="fixedTest20"?"freshTest20":"diagnostic3"];for(const [arm,v]of Object.entries(historical)){const r=document.createElement("tr");cell(r,arm==="pretrained"?"Official pretrained system":D.labels[arm]);for(const key of ["wall","centerline","junction"])cell(r,pct(v[key]),"number");el("historical-rows").append(r);}
}
function cases(){el("case").replaceChildren();for(const s of D.images.filter(s=>s.group===el("cohort").value)){const o=document.createElement("option");o.value=s.id;o.textContent=s.id;el("case").append(o);}tables();paint();}
async function paint(){
 const version=++paintVersion,s=current();if(!s)return;const arm=el("arm").value,repr=el("representation").value,view=el("view").value;el("viewer-status").textContent="Loading embedded prediction…";
 const [source,truth,pred]=await Promise.all([image(s.source),image(s.truth[repr]),image(s.predictions[arm][repr])]);if(version!==paintVersion)return;
 const canvas=el("viewer");canvas.width=s.width;canvas.height=s.height;const ctx=canvas.getContext("2d");ctx.fillStyle="#fff";ctx.fillRect(0,0,s.width,s.height);
 if(view==="overlay"||view==="difference")ctx.drawImage(source,0,0);
 if(view==="difference"){const a=document.createElement("canvas"),b=document.createElement("canvas");for(const c of[a,b]){c.width=s.width;c.height=s.height;}a.getContext("2d").drawImage(truth,0,0);b.getContext("2d").drawImage(pred,0,0);const ta=a.getContext("2d").getImageData(0,0,s.width,s.height).data,pa=b.getContext("2d").getImageData(0,0,s.width,s.height).data,out=ctx.createImageData(s.width,s.height);for(let i=0;i<ta.length;i+=4){const t=ta[i+3]>0,p=pa[i+3]>0;if(t||p){const color=t&&p?[44,155,102]:p?[216,42,128]:[17,158,194];out.data[i]=color[0];out.data[i+1]=color[1];out.data[i+2]=color[2];out.data[i+3]=255;}}a.getContext("2d").putImageData(out,0,0);ctx.globalAlpha=Number(el("opacity").value);ctx.drawImage(a,0,0);
 }else{ctx.globalAlpha=Number(el("opacity").value);if(view==="overlay"||view==="truth")ctx.drawImage(tinted(truth,"#119ec2"),0,0);if(view==="overlay"||view==="prediction")ctx.drawImage(tinted(pred,"#d82a80"),0,0);}ctx.globalAlpha=1;
 el("viewer-title").textContent=s.id+" · "+D.labels[arm];el("case-metrics").replaceChildren();for(const [label,key]of[["Centerline F1","centerline"],["Skeleton junction F1","junction"],["Wall IoU","wallIoU"]]){const p=document.createElement("span");p.textContent=label+": "+pct(s.metrics[arm][key]);el("case-metrics").append(p);}el("viewer-status").textContent="Embedded actual inference · "+s.width+" × "+s.height+" work grid · "+(repr==="centerline"?"same skeletonizer":"native output")+" · "+(arm.startsWith("hawp_")?"HAWP has no semantic wall-area output.":"");
}
function learning(){
 for(const arm of Object.keys(D.nativeAudit[0].arms)){const rows=D.nativeAudit.map(r=>r.arms[arm]),tr=document.createElement("tr");cell(tr,D.labels[arm]);cell(tr,pct(D.groups.fixedTest20.aggregate[arm].heatmapJunctionF1));cell(tr,pct(rows.reduce((a,v)=>a+(v.nativeGridJunctionF1||0),0)/rows.length));cell(tr,rows.filter(v=>v.nativeGridDetectedPoints===0).length+" / "+rows.length);el("native-audit-rows").append(tr);}
 el("training-rows").replaceChildren();for(const arm of["cnn_only","hawp_only","fusion"]){const r=D.training[arm],tr=document.createElement("tr"),c=r.parameterCounts;cell(tr,arm);cell(tr,num((c.cubi||0)+(c.hawp||0)));cell(tr,num(c.gate||0));cell(tr,"512 / present head");cell(tr,r.selected.stage+" "+r.selected.epoch);cell(tr,((r.selectedParameterAbsoluteDelta.cubi||0)+(r.selectedParameterAbsoluteDelta.hawp||0)).toFixed(4));el("training-rows").append(tr);}
 const canvas=el("curves"),ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height,l=52,t=22,r=25,b=38;ctx.clearRect(0,0,w,h);ctx.font="12px system-ui";ctx.fillStyle="#64766a";for(let i=0;i<=4;i++){const y=t+(h-t-b)*i/4;ctx.strokeStyle="#e1e8df";ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(w-r,y);ctx.stroke();ctx.fillText((1-i/4).toFixed(2),10,y+4);}for(let i=1;i<=8;i++)ctx.fillText(String(i),l+(w-l-r)*(i-1)/7-3,h-15);
 [["cnn_only","#15745b"],["hawp_only","#bd7533"],["fusion","#7054a3"]].forEach(([arm,color])=>{const rows=D.training[arm].epochs.filter(e=>e.stage!=="gate");ctx.strokeStyle=color;ctx.lineWidth=2.4;ctx.beginPath();rows.forEach((v,i)=>{const x=l+(w-l-r)*i/7,y=t+(h-t-b)*(1-v.validation.selectionScore);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();for(const v of rows){const x=l+(w-l-r)*(v.epoch-1)/7,y=t+(h-t-b)*(1-v.validation.selectionScore);ctx.beginPath();ctx.arc(x,y,v.epoch===D.training[arm].selected.epoch?6:3,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();if(v.epoch===D.training[arm].selected.epoch){ctx.strokeStyle="#17382f";ctx.stroke();}}});
}
for(const id of["case","representation","view"])el(id).onchange=paint;el("opacity").oninput=paint;el("arm").onchange=()=>{tables();paint();};el("cohort").onchange=cases;
for(const text of D.protocol.limits){const li=document.createElement("li");li.textContent=text;el("limits").append(li);}el("generated").textContent="Measured "+D.generated+" · original source revision "+D.protocol.referenceCommit.slice(0,7)+" · default planner unchanged.";
learning();cases();
</script></body></html>"""


if __name__=="__main__":
    build()
