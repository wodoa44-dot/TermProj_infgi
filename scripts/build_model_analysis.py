"""Build a standalone learning report from completed, verified model evidence.

No inference, downloads, report substitution or slide generation occurs.
All three evaluation runs and their frozen development selection must exist.
Comparison images are chosen after evaluation for explanation, never to change
which images contribute to the reported metrics.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "docs" / "model_evaluation"
DEMO_FOLDERS = {"high_quality_architectural/1191", "high_quality_architectural/2536", "high_quality_architectural/2530"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Completed evidence is required before building: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def local_image(path):
    """Read only image artifacts inside this authorized repository."""
    path = Path(str(path).replace("\\", "/"))
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("A report image must be an existing image artifact inside the repository.")
    with Image.open(path) as image:
        visual = image.convert("RGB")
        visual.thumbnail((1440, 1000), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        visual.save(buffer, format="WEBP", quality=90, method=6)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_evidence(directory):
    inspection = read_json(ROOT / "docs/model_inspection.json")
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path)
    selection_path = directory / "selection.json"
    selection = read_json(selection_path)
    files = {"dev768": directory / "development_768.json", "dev1024": directory / "development_1024.json", "holdout": directory / "holdout_selected.json"}
    reports = {key: read_json(path) for key, path in files.items()}
    manifest_hash = digest(manifest_path)
    for key, report in reports.items():
        if report.get("partition") != ("holdout" if key == "holdout" else "development"):
            raise ValueError(f"Unexpected evaluation partition: {key}")
        if report.get("manifestSha256") != manifest_hash or not report.get("samples") or report.get("imageCount") != len(report["samples"]):
            raise ValueError(f"Incomplete or mismatched evaluation evidence: {key}")
        if report.get("model", {}).get("checkpointSha256") != inspection["model"]["checkpoint_sha256"]:
            raise ValueError("Inspection and evaluation must use the same verified checkpoint.")
        for group in ["rooms", "icons"]:
            for field in ["meanIoU", "meanIoUExcludingBackground", "pixelAccuracy", "classIoU", "classPrecision", "classRecall", "classSupportPixels", "classPredictedPixels"]:
                if field not in report["aggregate"][group]:
                    raise ValueError(f"Required actual metric is absent: {key}/{group}/{field}")
    if reports["dev768"]["maxInputSide"] != 768 or reports["dev1024"]["maxInputSide"] != 1024:
        raise ValueError("The two development reports must represent the declared 768/1024 settings.")
    identity = lambda r: {(s["id"], s["imageSha256"], s["annotationSha256"]) for s in r["samples"]}
    if identity(reports["dev768"]) != identity(reports["dev1024"]):
        raise ValueError("Development settings must be compared on the same hashed inputs and annotations.")
    dev_hashes = {s["imageSha256"] for s in reports["dev768"]["samples"]}
    if dev_hashes & {s["imageSha256"] for s in reports["holdout"]["samples"]}:
        raise ValueError("Development and holdout must not share an image.")
    for sample in reports["holdout"]["samples"]:
        if sample["split"] != "test" or sample["officialFolder"].replace("\\", "/").strip("/") in DEMO_FOLDERS:
            raise ValueError("Holdout must use official test samples outside the original demonstration prefix.")
    if selection.get("partition") != "development" or selection.get("selected_max_side") not in {768, 1024} or selection.get("manifestSha256") != manifest_hash:
        raise ValueError("A development-only setting selection must be frozen before holdout.")
    references = selection.get("development_reports", [])
    if len(references) != 2:
        raise ValueError("Selection must identify both hashed development reports.")
    referenced_hashes = set()
    for entry in references:
        path = (directory / entry["path"]).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != entry.get("sha256"):
            raise ValueError("Selection references an unavailable or changed development report.")
        referenced_hashes.add(entry["sha256"])
    if referenced_hashes != {digest(files["dev768"]), digest(files["dev1024"])}:
        raise ValueError("Frozen selection does not reference these exact development runs.")
    holdout = reports["holdout"]
    if holdout.get("selectionSha256") != digest(selection_path) or holdout.get("frozenDevelopmentSelection") != selection or holdout["maxInputSide"] != selection["selected_max_side"]:
        raise ValueError("Holdout was not executed with this exact frozen development selection.")
    return inspection, manifest, selection, reports, files


def choose_cases(reports):
    """Choose explanatory result extremes plus a median without altering metrics."""
    cases, seen = [], set()

    def add(key, sample, reason):
        identity = (key, sample["id"])
        if identity not in seen:
            if not sample.get("artifacts", {}).get("colorComparison"):
                raise ValueError("A selected real comparison artifact is missing.")
            seen.add(identity)
            cases.append({"reportKey": key, "id": sample["id"], "officialFolder": sample["officialFolder"],
                          "reason": reason, "rooms": sample["rooms"], "icons": sample["icons"],
                          "runtime": sample["runtime"], "image": local_image(sample["artifacts"]["colorComparison"])})

    held = sorted(reports["holdout"]["samples"], key=lambda s: (s["rooms"]["meanIoU"], s["id"]))
    add("holdout", held[0], "Lowest holdout room mIoU")
    add("holdout", held[len(held) // 2], "Middle holdout room mIoU (upper middle when even)")
    add("holdout", held[-1], "Highest holdout room mIoU")
    door = [s for s in held if s["icons"]["classIoU"].get("Door") is not None]
    if door:
        add("holdout", min(door, key=lambda s: (s["icons"]["classIoU"]["Door"], s["id"])), "Lowest defined holdout Door IoU")
    for key in ["dev768", "dev1024"]:
        sample = min(reports[key]["samples"], key=lambda s: (s["rooms"]["meanIoU"], s["id"]))
        add(key, sample, f"Lowest development room mIoU at {reports[key]['maxInputSide']} px")
    return cases


def build_payload(directory):
    inspection, manifest, selection, reports, files = validate_evidence(directory)
    inspection_image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    if (inspection["sample"].get("path") != "dist/data/floorplan/cubicasa_01.png"
            or inspection["sample"].get("max_side") != 768
            or inspection["sample"].get("sha256") != digest(inspection_image)):
        raise ValueError("This walkthrough pairs the original 768-pixel cubicasa_01 inspection with its recorded overlay. Rerun the default inspector rather than mixing inputs.")
    summaries = {}
    for key, report in reports.items():
        summaries[key] = {name: report.get(name) for name in ["partition", "maxInputSide", "imageCount", "aggregate", "bootstrapCI", "runtime", "memory", "limitations", "generatedAtUtc", "manifestSha256", "sourceSha256", "environment", "model"]}
        summaries[key]["samples"] = [{name: sample.get(name) for name in ["id", "officialFolder", "split", "rooms", "icons", "runtime"]} for sample in report["samples"]]
        summaries[key]["reportSha256"] = digest(files[key])
    return {"inspection": inspection, "selection": selection, "reports": summaries,
            "cases": choose_cases(reports), "inputImage": local_image(inspection["sample"]["path"]),
            "polygonImage": local_image(ROOT / "dist/data/floorplan/cubicasa_01_overlay.png"),
            "manifestSelection": manifest.get("selection", {}),
            "manifestDataset": manifest.get("dataset", {}),
            "notes": "Visual cases are selected by measured results after all evaluation images were scored. Selection affects only the illustration gallery, not any evaluation metric. WebP previews are display adaptations; original raw masks and comparison PNGs remain the evaluation artifacts."}


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Room Planner - Understand the AI Model</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#193347;background:#edf3f8;font-size:16px;line-height:1.65}*{box-sizing:border-box}body{margin:0}button,select,input{font:inherit}button,a,select,input{touch-action:manipulation}button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #c97c12;outline-offset:3px}header,main,footer{max-width:1180px;margin:auto;padding:26px}header{padding-top:36px}h1{font-size:clamp(28px,4vw,46px);line-height:1.2;margin:10px 0}h2{font-size:28px;line-height:1.3;margin-top:0}h3{font-size:20px;margin:8px 0}p{margin:10px 0}.eyebrow{font-weight:700;color:#246f82;font-size:14px;letter-spacing:.06em;text-transform:uppercase}.muted{color:#516b7b;font-size:14px}.notice{padding:14px 18px;background:#e7f5f1;border-left:4px solid #268571;border-radius:6px}.warning{background:#fff5df;border-color:#b6812b}nav{position:sticky;top:0;z-index:3;background:#edf3f8f5;border-block:1px solid #ccdbe5;padding:10px max(20px,calc((100vw - 1128px)/2));display:flex;gap:7px;flex-wrap:wrap}button{border:1px solid #bbccd8;border-radius:7px;padding:9px 12px;background:white;color:#24475d;cursor:pointer}button[aria-current=step]{background:#205b7e;color:white;border-color:#205b7e}.panel{padding:26px;background:white;border:1px solid #d2e0e8;border-radius:12px;margin:0 0 20px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.tile{padding:15px;background:#f0f6fa;border-radius:8px}.tile strong{display:block;font-size:23px}.stage-flow{display:flex;flex-wrap:wrap;gap:10px}.stage-flow>span{padding:12px;background:#edf5f8;border:1px solid #c8dce5;border-radius:8px;flex:1;min-width:130px}img{display:block;width:100%;height:auto;border:1px solid #cfdee7;border-radius:7px;background:white}figure{margin:10px 0}figcaption{font-size:14px;color:#4f6879;margin:8px 0}select,input{width:100%;border:1px solid #abc2d1;border-radius:6px;padding:9px;background:white;color:#193347}label{display:block;font-weight:600;margin:12px 0 6px}code{font-family:Consolas,monospace;font-size:.92em;background:#edf3f7;padding:2px 5px;border-radius:3px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f5f8;padding:16px;border-radius:7px;font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 10px;text-align:left;border-bottom:1px solid #d9e5ed;vertical-align:top}th{background:#edf4f8}th:first-child{border-radius:6px 0 0 0}.table-wrap{overflow:auto}details{margin:16px 0}summary{font-weight:650;cursor:pointer}a{color:#17668e}.heads{display:flex;min-height:54px;border-radius:8px;overflow:hidden;margin:18px 0}.heads>span{display:flex;align-items:center;justify-content:center;color:white;font-weight:700;padding:7px;text-align:center;font-size:14px}.head-junction{background:#526d94;flex:21}.head-room{background:#2c8777;flex:12}.head-icon{background:#ab6c37;flex:11}.step[hidden]{display:none}.metric-label{font-size:14px;color:#516b7b}.big-number{font-size:28px;font-weight:750;color:#205b7e}.case-legend{background:#f7f1f4;padding:10px;border-radius:6px;font-size:14px}.question{border-top:1px solid #d5e2eb;margin-top:18px;padding-top:14px;font-weight:600}footer{font-size:14px}.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}@media(max-width:750px){header,main,footer{padding:18px}.panel{padding:18px}.grid,.tiles{grid-template-columns:1fr}nav{position:static;padding:10px 18px}nav button{flex:1;min-width:140px}h2{font-size:24px}}@media print{nav,.interactive-control{display:none}.step[hidden]{display:block}.panel{break-inside:avoid}body{background:white}header,main,footer{max-width:none;padding:10px}details>div,details>pre{display:block}}
</style></head><body>
<header><div class="eyebrow">EF2039 / model analysis and evaluation</div><h1>Understand the AI behind Room Planner.</h1><p>Follow a real floorplan through preprocessing, the official pretrained network, semantic masks, reviewed polygons and measured evaluation.</p><div class="notice">This page contains actual recorded inference and evaluation results. It runs without installation or external libraries. It does not run the CNN in your browser.</div><p class="muted"><a href="RoomPlanner.html">Open Room Planner</a> · <a href="RoomPlannerAdaptation.html">New: native-data training repair and paired results</a> · <a href="https://github.com/wodoa44-dot/TermProj_infgi">Source and reproduction instructions</a></p></header>
<nav aria-label="Learning stages"><button data-step="input" aria-controls="input" aria-current="step">1. Input image</button><button data-step="preprocess" aria-controls="preprocess">2. Preprocessing</button><button data-step="cnn" aria-controls="cnn">3. Hourglass CNN</button><button data-step="masks" aria-controls="masks">4. Masks &amp; errors</button><button data-step="polygons" aria-controls="polygons">5. Polygons &amp; scale</button><button data-step="evaluation" aria-controls="evaluation">6. Evaluation</button></nav>
<main>
<section class="step" id="input"><div class="panel"><div class="eyebrow">Task: identify architectural regions</div><h2>Start with an image, not a furniture request.</h2><div class="grid"><div><p>The model receives a floorplan. Its task is to label room and icon classes at image pixels. Furniture sizes, locks and user preferences enter the application later.</p><p>CubiCasa was selected because its class vocabulary matches rooms, walls, doors, windows and fixed fixtures. This task-fit explanation is not a head-to-head architecture benchmark.</p><div class="tiles"><div class="tile"><span>Original image</span><strong id="original-size"></strong></div><div class="tile"><span>Parameters</span><strong id="parameter-count"></strong></div><div class="tile"><span>Execution</span><strong>CPU</strong><span id="cpu-threads"></span></div></div><p class="muted" id="inspection-date"></p><p class="question">Can you explain why the model output is a labeled image rather than a finished furniture layout?</p></div><figure><img id="input-image" alt="Actual original CubiCasa floorplan used for tensor-path inspection"><figcaption>Actual inspection input. Physical dimensions are not inferred from the image.</figcaption></figure></div></div><div class="panel"><h3>Keep the two jobs separate</h3><div class="stage-flow"><span>Image preparation</span><span>CNN pixel labels</span><span>Geometry review + measured scale</span><span>Browser furniture search</span></div><p>The neural model is unchanged. The browser optimizer is explicit geometry, search and walking-route logic; the English requirement parser is not an LLM/VLM.</p></div></section>
<section class="step" id="preprocess" hidden><div class="panel"><div class="eyebrow">Input: RGB pixels / output: float tensor</div><h2>Prepare the numbers the network expects.</h2><p>Apply EXIF orientation, convert to RGB, preserve aspect ratio with a maximum input side, reorder the channels, then normalize.</p><pre id="preprocess-shape"></pre><div class="grid"><div><h3>Try the normalization formula</h3><label for="pixel-value">Illustrative pixel value (0–255)</label><input class="interactive-control" id="pixel-value" type="range" min="0" max="255" value="128"><p id="normalization-result" class="big-number" aria-live="polite"></p><code>normalized = 2 × pixel / 255 − 1</code><p class="muted">This calculator illustrates the formula; it does not change recorded inference.</p></div><div><h3>Actual observed input</h3><pre id="input-range"></pre><p>The allowed interval is −1 to 1. An individual resized image need not contain every intensity.</p><p class="question">Resizing changes pixels. Does it reveal the room's length in meters?</p></div></div></div></section>
<section class="step" id="cnn" hidden><div class="panel"><div class="eyebrow">Actual source + official pretrained weights</div><h2>Reduce the grid, then recover spatial detail.</h2><p>The hourglass combines smaller-grid context with larger-grid lateral features. Residual and lateral connections add features after alignment; they do not concatenate channels.</p><label for="module-picker">Inspect an observed module</label><select class="interactive-control" id="module-picker"></select><pre id="module-shape" aria-live="polite"></pre><p id="odd-shape-note" class="notice"></p><details><summary>Show all actual tensor-shape observations</summary><div class="table-wrap"><table><thead><tr><th>Order</th><th>Module</th><th>Input</th><th>Output</th></tr></thead><tbody id="trace-table"></tbody></table></div></details><h3>The final 44 channels have three roles</h3><div class="heads"><span class="head-junction">21 junctions</span><span class="head-room">12 rooms</span><span class="head-icon">11 icons</span></div><div class="table-wrap"><table><thead><tr><th>Slice</th><th>Activation / use</th><th>Actual range</th></tr></thead><tbody id="head-table"></tbody></table></div><p>Only the junction group passes through sigmoid inside the model. Room/icon outputs are raw logits; negatives and values above one are valid. The current semantic-contour exporter does not use the 21 junction channels.</p><p class="question">Why is “44 output channels” different from “44 detected objects”?</p></div></section>
<section class="step" id="masks" hidden><div class="panel"><div class="eyebrow">Prediction versus original SVG annotations</div><h2>Look at errors as well as successful regions.</h2><p>Room and icon logits are resized to the original image size, separately normalized with softmax, then assigned their maximum-scoring class at each pixel.</p><label for="case-picker">Choose a real evaluated case</label><select class="interactive-control" id="case-picker"></select><p id="case-description"></p><div id="case-metrics" class="tiles"></div><figure><img id="case-image" alt="Recorded original input, predicted masks, official SVG ground truth and error maps"><figcaption class="case-legend">Top row: rooms. Bottom row: icons. Columns: original input, prediction, original SVG ground truth, disagreement pixels. Magenta marks pixel disagreement; white marks agreement.</figcaption></figure><p class="muted" id="case-selection-note"></p><p class="notice warning">Gallery cases are selected after evaluation to show lower, middle and higher results. This visualization choice never changes the full evaluation sample or aggregate metrics. Previews are compressed display adaptations; raw class masks remain the evaluation artifacts.</p><p class="question">Could a high overall pixel accuracy still hide missed doors?</p></div></section>
<section class="step" id="polygons" hidden><div class="panel"><div class="eyebrow">Pixel labels become reviewed geometry</div><h2>Contours are useful, but they need inspection.</h2><div class="grid"><figure><img id="polygon-image" alt="Original real inspection sample with predicted geometry overlay"><figcaption>Existing actual CubiCasa sample overlay. It is a prediction, not verified building geometry.</figcaption></figure><div><p>OpenCV finds connected contours, retains holes, simplifies boundaries and filters small regions. Vertices stay in original-image pixels. Railings are wall obstacles; non-door/window icon classes become fixed fixtures.</p><div class="table-wrap"><table><thead><tr><th>Predicted group</th><th>Components</th><th>Interior holes</th></tr></thead><tbody id="polygon-counts"></tbody></table></div><p>Component counts are not verified physical object counts. One room may split into several predictions. Thin structures may disappear; boundaries may be self-touching.</p><p>The exporter does not implement the authors' full junction-based vector reconstruction. Softmax confidence is not a calibrated guarantee of geometry correctness.</p></div></div></div><div class="panel"><h3>Supply a measured scale before arranging furniture</h3><div class="grid"><div><label for="reference-pixels">Illustrative reference length (pixels)</label><input class="interactive-control" id="reference-pixels" type="number" value="300" min="1"><label for="reference-meters">Known real length (meters)</label><input class="interactive-control" id="reference-meters" type="number" value="3" min=".01" step=".1"></div><div><p id="scale-example" class="big-number" aria-live="polite"></p><p class="muted">An illustrative calculation, not a measured dimension of this sample house. A 1.2 m desk is used only to explain unit conversion.</p><p>The browser then searches positions with geometry, walking clearance and user constraints. The CNN does not predict these placements or scores.</p></div></div></div></section>
<section class="step" id="evaluation" hidden><div class="panel"><div class="eyebrow">Actual fixed-subset measurements</div><h2>Choose on development data; report the separate holdout.</h2><p id="evaluation-protocol"></p><p id="selection-explanation" class="notice"></p><p class="notice warning">The two development settings use the same images. The holdout uses different images and only the frozen selected setting. Differences between development and holdout values are not a paired improvement test or a population-generalization guarantee.</p><div class="table-wrap"><table><thead><tr><th>Run</th><th>Images</th><th>Room mIoU</th><th>Icon mIoU</th><th>Door IoU</th><th>Window IoU</th><th>Median inference</th></tr></thead><tbody id="aggregate-table"></tbody></table></div><label for="metric-run">Inspect all classes for a run</label><select class="interactive-control" id="metric-run"></select><div id="per-class"></div><p class="muted">IoU = TP / (TP + FP + FN). Precision uses predicted-class pixels; recall uses ground-truth-class pixels. An undefined denominator is shown as “n/a”, never silently replaced with zero or one. Aggregate metrics come from summed confusion matrices, not the mean of per-image mIoUs.</p><details open><summary>Subset variability and timing scope</summary><div id="uncertainty"></div></details><details><summary>All per-image results</summary><div class="table-wrap"><table><thead><tr><th>Image / official folder</th><th>Run</th><th>Room mIoU</th><th>Icon mIoU</th><th>Door IoU</th><th>Inference seconds</th></tr></thead><tbody id="all-images"></tbody></table></div></details><details><summary>Frozen decision and verified provenance</summary><pre id="provenance"></pre></details><p class="question">What does model accuracy measure that the collision/layout oracle does not?</p></div><div class="panel"><h3>Reproduce these two kinds of evidence</h3><pre>python -m floorplan_backend.inspect_model
python -m floorplan_backend.evaluate --help
python scripts/build_model_analysis.py</pre><p>Actual commands, fixed manifests and generated reports are in the repository. The inspection downloads nothing and measures the tensor path. The evaluator uses original SVG ground truth. This HTML contains recorded results and does not execute a model.</p><p id="recorded-runtime" class="muted"></p></div></section>
</main><footer><p>CubiCasa5K dataset adaptations: CC BY-NC-SA 4.0. Upstream source/model: CC BY-NC 4.0. Retain applicable attribution and noncommercial/share-alike terms.</p><p><a href="https://github.com/CubiCasa/CubiCasa5k">Official model source</a> · <a href="https://zenodo.org/records/2613548">Official dataset</a> · <a href="https://github.com/wodoa44-dot/TermProj_infgi">Project source</a></p><details><summary>Attribution and redistribution notices</summary><pre>__NOTICES__</pre></details><p>Educational model-analysis report. No course presentation slides are generated.</p></footer>
<script>
"use strict";const DATA=__DATA__;const byId=id=>document.getElementById(id);const write=(id,value)=>byId(id).textContent=String(value);const percent=value=>typeof value==="number"&&Number.isFinite(value)?(100*value).toFixed(2)+"%":"n/a";const seconds=value=>typeof value==="number"&&Number.isFinite(value)?value.toFixed(3)+" s":"n/a";const number=value=>typeof value==="number"?value.toLocaleString("en-US"):"n/a";const shape=value=>"["+value.join(", ")+"]";const names={dev768:"Development / 768 px",dev1024:"Development / 1024 px",holdout:"Holdout / selected "+DATA.reports.holdout.maxInputSide+" px"};
function row(parent,values){const tr=document.createElement("tr");for(const value of values){const td=document.createElement(parent.tagName==="THEAD"?"th":"td");if(parent.tagName==="THEAD")td.scope="col";td.textContent=String(value);tr.append(td);}parent.append(tr);}
function option(parent,value,label){const item=document.createElement("option");item.value=value;item.textContent=label;parent.append(item);}
function stage(id){if(![...document.querySelectorAll(".step")].some(s=>s.id===id))id="input";document.querySelectorAll(".step").forEach(s=>s.hidden=s.id!==id);document.querySelectorAll("nav button").forEach(b=>{if(b.dataset.step===id)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current");});history.replaceState(null,"","#"+id);}
document.querySelectorAll("nav button").forEach(b=>b.addEventListener("click",()=>stage(b.dataset.step)));stage(location.hash.slice(1));
const I=DATA.inspection;byId("input-image").src=DATA.inputImage;byId("polygon-image").src=DATA.polygonImage;write("original-size",I.sample.original_image_size.width+" × "+I.sample.original_image_size.height);write("parameter-count",number(I.model.total_parameters));write("cpu-threads",I.runtime.threads+" PyTorch threads");write("inspection-date","Inspection recorded "+I.recorded_at+". No training or fine-tuning was performed.");write("preprocess-shape","Original: "+I.sample.original_image_size.width+" × "+I.sample.original_image_size.height+" px\nMax side: "+I.sample.max_side+" px\nActual tensor: "+shape(I.input.shape)+"\nFloat32 RGB normalization: "+I.sample.normalization);write("input-range","Minimum: "+I.input.minimum.toFixed(6)+"\nMaximum: "+I.input.maximum.toFixed(6)+"\nMean: "+I.input.mean.toFixed(6)+"\nAll finite: "+I.input.all_finite);
function normalize(){const pixel=Number(byId("pixel-value").value);write("normalization-result",pixel+" becomes "+(2*pixel/255-1).toFixed(4));}byId("pixel-value").oninput=normalize;normalize();
I.salient_module_trace.forEach((m,index)=>{option(byId("module-picker"),index,m.order+". "+m.module+" ("+m.type+")");row(byId("trace-table"),[m.order,m.module,shape(m.input_shape),shape(m.output_shape)]);});function moduleView(){const m=I.salient_module_trace[Number(byId("module-picker").value)];write("module-shape",m.module+" / "+m.type+"\nInput:  "+shape(m.input_shape)+"\nOutput: "+shape(m.output_shape));}byId("module-picker").onchange=moduleView;moduleView();write("odd-shape-note","Observed alignment: upsample1 emits 128 × 192; the r13_b skip is 129 × 192. The official _upsample_add resizes before addition. Raw final output "+shape(I.output.shape)+" is explicitly decoded back to the original image grid.");
for(const [key,g] of Object.entries(I.output_groups))row(byId("head-table"),[g.channel_slice+(g.used_by_current_exporter?" / used":" / unused"),key.replaceAll("_"," ")+"; "+g.activation,g.minimum.toPrecision(7)+" to "+g.maximum.toPrecision(7)]);
DATA.cases.forEach((c,index)=>option(byId("case-picker"),index,c.reason+" / "+c.id));function caseView(){const c=DATA.cases[Number(byId("case-picker").value)];write("case-description",names[c.reportKey]+" · "+c.id+" · official folder: "+c.officialFolder);const box=byId("case-metrics");box.replaceChildren();for(const [label,value] of [["Room mIoU",c.rooms.meanIoU],["Icon mIoU",c.icons.meanIoU],["Door IoU",c.icons.classIoU.Door]]){const tile=document.createElement("div");tile.className="tile";const name=document.createElement("span");name.textContent=label;const score=document.createElement("strong");score.textContent=percent(value);tile.append(name,score);box.append(tile);}byId("case-image").src=c.image;}byId("case-picker").onchange=caseView;caseView();write("case-selection-note",DATA.notes);
for(const key of Object.keys(I.polygon_export.feature_counts))row(byId("polygon-counts"),[key,I.polygon_export.feature_counts[key],I.polygon_export.hole_counts[key]]);function scaleExample(){const px=Number(byId("reference-pixels").value),meters=Number(byId("reference-meters").value);write("scale-example",px>0&&meters>0?(px/meters).toFixed(1)+" px/m → 1.2 m desk = "+(1.2*px/meters).toFixed(1)+" px":"Enter positive reference lengths.");}byId("reference-pixels").oninput=scaleExample;byId("reference-meters").oninput=scaleExample;scaleExample();
write("evaluation-protocol","Development: "+DATA.reports.dev768.imageCount+" official validation images evaluated at 768 and 1024 px. Frozen selection: "+DATA.selection.selected_max_side+" px. Separate holdout: "+DATA.reports.holdout.imageCount+" official test images, excluding the original three demonstration folders. The checkpoint is unchanged.");
const decision=DATA.selection.measured_comparison;if(decision){write("selection-explanation","The development-only rule selected "+DATA.selection.selected_max_side+" px. The combined non-background room/icon mIoU changed from "+percent(decision.baseline_combined_non_background_miou)+" to "+percent(decision.candidate_combined_non_background_miou)+" ("+(decision.gain*100).toFixed(2)+" percentage points), while median inference time was "+decision.median_inference_time_ratio.toFixed(2)+" times the baseline. "+(DATA.selection.selected_max_side===DATA.selection.rule.candidate_max_side?"The larger input passed the frozen acceptance conditions on this subset.":"The larger input did not pass every frozen acceptance condition on this subset.")+" Individual classes can behave differently. This compares input settings, not different architectures.");}else write("selection-explanation",DATA.selection.rationale||"The exact frozen development decision is recorded below.");
for(const [key,r] of Object.entries(DATA.reports)){option(byId("metric-run"),key,names[key]);row(byId("aggregate-table"),[names[key],r.imageCount,percent(r.aggregate.rooms.meanIoU),percent(r.aggregate.icons.meanIoU),percent(r.aggregate.icons.classIoU.Door),percent(r.aggregate.icons.classIoU.Window),seconds(r.runtime.inferenceSeconds.median)]);for(const s of r.samples)row(byId("all-images"),[s.id+" / "+s.officialFolder,names[key],percent(s.rooms.meanIoU),percent(s.icons.meanIoU),percent(s.icons.classIoU.Door),seconds(s.runtime.inferenceSeconds)]);}
function metricView(){const r=DATA.reports[byId("metric-run").value],container=byId("per-class");container.replaceChildren();for(const [key,title] of [["rooms","Room classes"],["icons","Icon classes"]]){const m=r.aggregate[key],heading=document.createElement("h3");heading.textContent=title;const summary=document.createElement("p");summary.className="muted";summary.textContent="mIoU: "+percent(m.meanIoU)+" · mIoU excluding Background/Empty: "+percent(m.meanIoUExcludingBackground)+" · pixel accuracy: "+percent(m.pixelAccuracy);const wrap=document.createElement("div");wrap.className="table-wrap";const table=document.createElement("table"),head=document.createElement("thead");row(head,["Class","IoU","Precision","Recall","Ground-truth pixels","Predicted pixels"]);const body=document.createElement("tbody");for(const name of Object.keys(m.classIoU))row(body,[name,percent(m.classIoU[name]),percent(m.classPrecision[name]),percent(m.classRecall[name]),number(m.classSupportPixels[name]),number(m.classPredictedPixels[name])]);table.append(head,body);wrap.append(table);container.append(heading,summary,wrap);}const u=byId("uncertainty");u.replaceChildren();for(const key of ["rooms","icons"]){const ci=r.bootstrapCI?.[key],p=document.createElement("p");p.textContent=ci?.enabled?key+": descriptive "+Math.round(ci.level*100)+"% image-resampling percentile interval for aggregate mIoU "+percent(ci.intervals.meanIoU.lower)+" to "+percent(ci.intervals.meanIoU.upper)+" ("+ci.repetitions+" repetitions). "+ci.scope:key+": no bootstrap interval recorded.";u.append(p);}const scope=document.createElement("p");scope.className="muted";scope.textContent="Inference timings include network forward, full-resolution interpolation, softmax and class selection. They exclude image/model loading, contour export and HTTP overhead. Fixed subset and single-machine results are not complete-benchmark or browser-latency claims.";u.append(scope);}byId("metric-run").value="holdout";byId("metric-run").onchange=metricView;metricView();write("provenance",JSON.stringify({checkpointSha256:I.model.checkpoint_sha256,sourceCommit:I.model.source_commit,manifestSelection:DATA.manifestSelection,frozenDecision:DATA.selection,reports:Object.fromEntries(Object.entries(DATA.reports).map(([key,r])=>[key,{generatedAtUtc:r.generatedAtUtc,manifestSha256:r.manifestSha256,reportSha256:r.reportSha256,sourceSha256:r.sourceSha256}]))},null,2));write("recorded-runtime","Tensor inspection: Python "+I.runtime.python+", PyTorch "+I.runtime.torch+", "+I.runtime.device+", "+I.runtime.threads+" threads. Other runs retain their own environment and source hashes in the recorded reports.");
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=EVALUATION)
    parser.add_argument("--output", type=Path, default=ROOT / "ModelAnalysis.html")
    args = parser.parse_args()
    try:
        payload = build_payload(args.evaluation_dir.resolve())
        data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        page = PAGE.replace("__DATA__", data).replace("__NOTICES__", html.escape(notices))
        if '<script src=' in page or '<link rel="stylesheet"' in page:
            raise ValueError("The learning report must not contain external script/style dependencies.")
        args.output.write_text(page, encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Learning report not built: {error}\n")
    print(json.dumps({"file": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": digest(args.output), "embedded_comparison_cases": len(payload["cases"]),
                      "evaluated_runs": {key: r["imageCount"] for key, r in payload["reports"].items()},
                      "external_runtime_dependencies": False}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
