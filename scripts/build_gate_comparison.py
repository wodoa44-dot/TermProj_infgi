"""Build a self-contained, English comparison from actual locked test outputs."""
from __future__ import annotations
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.data import WORK, STUDY, read, sha, write, geometry_targets


def png_url(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def overlay(mask, color):
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = color
    return png_url(Image.fromarray(rgba))


def build():
    report = read(STUDY / "test_results.json")
    selection = read(STUDY / "selection.json")
    manifest = read(STUDY / "manifest.json")
    samples = [item for item in manifest["samples"] if item["partition"] == "test"]
    images = []
    output = WORK / "runs" / selection["runId"] / "test_masks"
    for sample in samples:
        with Image.open(WORK / sample["image"]) as source:
            scan = source.convert("RGB")
        walls, _, _, _ = geometry_targets(read(WORK / sample["annotation"]), scan.size)
        row = {"id": sample["id"], "image": png_url(scan), "width": scan.width, "height": scan.height,
               "truth": overlay(walls > 0, [0, 188, 212, 180]), "masks": {}}
        for stage in ("pretrained", "gate", "joint"):
            with np.load(output / (sample["id"] + "_" + stage + ".npz"), allow_pickle=False) as masks:
                row["masks"][stage] = overlay(masks["room_mask"] == 2, [236, 65, 93, 160])
        images.append(row)
    data = json.dumps({"report": report, "selection": selection["arms"], "images": images},
                      separators=(",", ":")).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Room Planner | Learned Gate Pilot</title>
<style>
:root{font-family:Inter,system-ui,sans-serif;color:#dfe8f8;background:#0b1120;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;display:grid;grid-template-columns:288px minmax(0,1fr)}
aside{height:100dvh;position:sticky;top:0;overflow-y:auto;overscroll-behavior:contain;border-right:1px solid #29344b;padding:26px 22px;background:#111a2c}
main{min-width:0;padding:30px clamp(18px,3vw,44px) 55px}h1{font-size:28px;margin:8px 0 12px}h2{font-size:19px;margin:0 0 15px}h3{font-size:16px;margin:0 0 9px}
p{font-size:14px;line-height:1.65;color:#b5c5de;margin:10px 0}small,.muted{color:#a8bad6;font-size:12px;line-height:1.6}.eyebrow{font-size:11px;letter-spacing:2px;color:#61d6c0;text-transform:uppercase;font-weight:700}
section,.panel{background:#141f33;border:1px solid #2a3751;border-radius:15px;padding:20px;margin:22px 0}
a{color:#75dfd0}label{display:block;font-size:14px;margin:18px 0 9px}select,button{font:inherit;color:inherit;background:#1c2b46;border:1px solid #435572;border-radius:7px;padding:9px;max-width:100%}select{width:100%}button{cursor:pointer}button:hover{background:#2d4263}
.controls{display:flex;gap:8px;justify-content:space-between;margin:12px 0}.pill{display:inline-block;border:1px solid #377b70;color:#8febd7;padding:6px 11px;border-radius:20px;font-size:12px}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px}.card{border:1px solid #35445e;border-radius:10px;padding:14px;background:#0e182a}
.canvas-wrap{background:#e8edf4;border-radius:6px;display:flex;justify-content:center;align-items:flex-start;min-height:160px;overflow:hidden}
canvas{max-width:100%;height:auto;max-height:500px;object-fit:contain}.metric{font-variant-numeric:tabular-nums;font-size:12px;line-height:1.9}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:11px 9px;border-bottom:1px solid #2a3952;white-space:nowrap}th{color:#a6c4e7}.table-wrap{overflow-x:auto}
.positive{color:#76e2c4}.negative{color:#ffa1b3}.warn{border-left:3px solid #eeb969;padding-left:13px}ul{padding-left:19px;color:#b5c5de;font-size:13px;line-height:1.7}
footer{font-size:12px;color:#9eafcc;line-height:1.8;margin-top:25px}input{accent-color:#6cddc5}tr.active{background:#213752}
@media(max-width:1100px){.cards{grid-template-columns:1fr}.card canvas{max-height:380px}}
@media(max-width:650px){body{display:block}aside{position:relative;height:auto;max-height:46dvh;border-right:0;border-bottom:1px solid #29344b}main{padding:20px 14px}}
</style></head><body>
<aside id="settings"><div class="eyebrow">Room Planner / Research</div><h2 style="margin-top:12px">Learned Gate Pilot</h2>
<p>Three actual model versions. One fixed test cohort.</p><a href="RoomPlanner.html">Open the current planner →</a>
<label for="scene">Test floorplan</label><select id="scene"></select>
<div class="controls"><button id="previous">← Previous</button><button id="next">Next →</button></div>
<label><input type="checkbox" id="prediction" checked> Predicted Wall pixels</label>
<label><input type="checkbox" id="truth"> Corrected target ribbons</label>
<p><span style="color:#ff7893">■ Pink</span> = predicted Wall<br><span style="color:#21d4e6">■ Cyan</span> = SKv4 target</p>
<div class="panel"><h3>Controlled comparison</h3><ul>
<li>64 training scans</li><li>16 validation scans</li><li>20 locked test scans</li><li>One seed: 2039</li>
<li>Same images and resize</li><li>Same official pretrained backbones</li><li>Same protected openings</li><li>Same graph decoder</li></ul></div>
<h3>What was trained?</h3><p><b>Gate:</b> 16,598 fusion parameters. Both networks stay frozen.</p>
<p><b>Joint:</b> Gate + 42,328 CubiCasa output parameters + 775,332 HAWP dense line/junction head parameters.</p>
<p>Both backbones and HAWP's sparse verifier stay frozen. This is partial head fine-tuning.</p>
<div class="panel"><h3>Reading the scores</h3><p>Wall IoU measures overlap. Centerline F1 measures the wall skeleton. Junction F1 matches skeleton endpoints and branches.</p>
<p>Main structural tolerance: 1% of the input image diagonal. Higher is better.</p></div>
<p class="warn">These corrected, reduced scans use derived graph ribbons. Scores are not directly comparable with the earlier original-SVG benchmark.</p>
<p>Every test plan is available here. No failed plan has been removed. Initial selection is the first test item, before viewing results.</p>
<a href="RoomPlannerPretrained.html">Frozen pretrained planner →</a>
</aside>
<main><div class="eyebrow">Supervised adaptation · actual GPU experiment</div>
<h1>Can a learned Gate improve floorplan structure?</h1>
<p>Compare the unchanged pretrained pipeline, Gate-only training and native output-head fine-tuning. Results are measured on the same 20 held-out scans.</p>
<span class="pill">Offline report · all images and results embedded</span>
<section><h2>Locked test results</h2><div class="table-wrap"><table id="summary"></table></div>
<p class="muted">Main values are macro means over 20 images. Pooled Wall IoU is shown separately. Epochs were selected only on validation: Gate 12 / Joint 8.</p></section>
<section><h2 id="sceneTitle">Floorplan comparison</h2><div class="cards" id="cards"></div>
<p class="muted">These scans are low resolution. Display scaling adds no image detail. Overlays show actual final Wall masks, not manual corrections.</p></section>
<section><h2>Improvements and failures</h2><div id="failures"></div>
<p class="warn">A small, single-seed pilot does not establish general performance on new building styles or original-resolution scans. The existing public planner remains on the preserved pretrained selection.</p></section>
<section><h2>All test images</h2><p class="muted">Click a plan to inspect its overlay. Values are Wall IoU / centerline F1 / junction F1.</p><div class="table-wrap"><table id="allResults"></table></div></section>
<footer>
Source: <a href="https://huggingface.co/datasets/Tristan12138/cubicasa5k-skv4/tree/d235c00ecc6994c97981330fd9d5a05f83e37d15">pinned SKv4 release</a>,
derived from <a href="https://github.com/CubiCasa/CubiCasa5k">CubiCasa5K</a> (Kalervo et al., 2019). Images and target adaptations: CC BY-NC-SA 4.0. Noncommercial educational use.<br>
SKv4's converter filters ink-poor walls and short spurs; accepted plans are a selected subset. All displayed predictions were produced by the repository's recorded experiment.<br>
This HTML does not train or run neural models. New-image inference requires the optional Python environment and separately prepared official weights. No ChatGPT account or OpenAI API is used.
</footer></main>
<script id="study" type="application/json">__DATA__</script>
<script>
'use strict';
const study=JSON.parse(document.getElementById('study').textContent);
const arms=['pretrained','gate','joint'];
const names={pretrained:'Pretrained reference',gate:'Learned Gate',joint:'Joint head fine-tuning'};
const pct=x=>(100*x).toFixed(2)+'%';
const scene=document.getElementById('scene');
let renderToken=0;
for(const [i,item] of study.images.entries()){const opt=document.createElement('option');opt.value=i;opt.textContent=item.id;scene.append(opt);}
function metrics(arm,index){const m=study.report.arms[arm].rows[index].metrics;return [m.wallIoU,m.structure['0.01'].centerline.f1,m.structure['0.01'].junctions.f1];}
document.getElementById('summary').innerHTML='<tr><th>Version</th><th>Wall IoU</th><th>Centerline F1</th><th>Junction F1</th><th>Pooled IoU</th></tr>'+arms.map(a=>{const m=study.report.arms[a].aggregate;return '<tr><td>'+names[a]+'</td><td>'+pct(m.wall)+'</td><td>'+pct(m.centerline)+'</td><td>'+pct(m.junction)+'</td><td>'+pct(m.pooledWallIoU)+'</td></tr>';}).join('');
document.getElementById('failures').innerHTML=['gate','joint'].map(a=>'<h3>'+names[a]+' vs pretrained</h3><p>'+['wall','centerline','junction'].map(k=>{const x=study.report.pairedAgainstPretrained[a][k];return k+': <span class="positive">'+x.wins+' better</span>, '+x.ties+' tied, <span class="negative">'+x.losses+' worse</span>';}).join('<br>')+'</p>').join('')+'<p>All 60 outputs preserve the predicted Door/Window masks. New Wall pixels inside those predicted openings: 0. Ground-truth opening errors can still exist.</p>';
document.getElementById('allResults').innerHTML='<tr><th>Plan</th>'+arms.map(a=>'<th>'+names[a]+'</th>').join('')+'</tr>'+study.images.map((im,i)=>'<tr data-index="'+i+'"><td><button type="button" data-select="'+i+'">'+im.id+'</button></td>'+arms.map(a=>'<td>'+metrics(a,i).map(pct).join(' / ')+'</td>').join('')+'</tr>').join('');
function loadImage(url){return new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=reject;image.src=url;});}
async function render(){
 const token=++renderToken,index=Number(scene.value),item=study.images[index];
 document.getElementById('sceneTitle').textContent=item.id+' · same scan, three model versions';
 document.querySelectorAll('#allResults tr[data-index]').forEach(row=>row.classList.toggle('active',Number(row.dataset.index)===index));
 document.getElementById('cards').innerHTML=arms.map(a=>'<article class="card"><h3>'+names[a]+'</h3><div class="canvas-wrap"><canvas id="canvas-'+a+'" width="'+item.width+'" height="'+item.height+'" aria-label="'+names[a]+' overlay"></canvas></div><p class="metric">Wall IoU '+pct(metrics(a,index)[0])+'<br>Centerline F1 '+pct(metrics(a,index)[1])+'<br>Junction F1 '+pct(metrics(a,index)[2])+'</p></article>').join('');
 const bg=await loadImage(item.image);
 await Promise.all(arms.map(async a=>{
  const [mask,truth]=await Promise.all([loadImage(item.masks[a]),loadImage(item.truth)]);
  if(token!==renderToken)return;
  const ctx=document.getElementById('canvas-'+a).getContext('2d');
  ctx.drawImage(bg,0,0);if(document.getElementById('prediction').checked)ctx.drawImage(mask,0,0);if(document.getElementById('truth').checked)ctx.drawImage(truth,0,0);
 }));
 if(token===renderToken)document.body.dataset.ready='true';
}
scene.addEventListener('change',render);
for(const id of ['prediction','truth'])document.getElementById(id).addEventListener('change',render);
document.getElementById('previous').onclick=()=>{scene.value=(Number(scene.value)+19)%20;render();};
document.getElementById('next').onclick=()=>{scene.value=(Number(scene.value)+1)%20;render();};
document.getElementById('allResults').onclick=e=>{if(e.target.dataset.select!==undefined){scene.value=e.target.dataset.select;render();document.getElementById('sceneTitle').scrollIntoView({block:'start'});}};
render().catch(e=>{document.body.dataset.error=e.message;console.error(e);});
</script></body></html>"""
    path = ROOT / "RoomPlannerTraining.html"
    path.write_text(template.replace("__DATA__", data), encoding="utf-8")
    print(json.dumps({"path": path.name, "bytes": path.stat().st_size, "sha256": sha(path),
                      "testImages": len(images), "externalRuntimeFiles": 0}))


if __name__ == "__main__":
    build()
