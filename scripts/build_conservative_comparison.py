"""Build the separate conservative Door comparison from completed paired evidence only.

The builder never runs a model, changes a decoder, chooses test offsets or
fabricates a result. Evaluation sampling and illustrative case selection are
separate. Original model-analysis reports remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import re
import statistics

from build_model_analysis import PAGE as MODEL_PAGE, digest, local_image, read_json

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/conservative_improvement"
TARGETS = [("rooms", "Wall", "wall"), ("icons", "Door", "door")]


def profile(value):
    result = {"max_side": int(value["max_side"]), "wall_alpha": float(value["wall_alpha"]), "door_bias": float(value["door_bias"])}
    if not all(math.isfinite(result[key]) for key in ["wall_alpha", "door_bias"]):
        raise ValueError("The mixing coefficient and Door offset must be finite recorded numbers.")
    if result["wall_alpha"] not in {0, .25, .5, .75, 1} or result["door_bias"] not in {0, .25, .5, .75, 1}:
        raise ValueError("The recorded rotation profile must use the five predeclared settings.")
    return result


def checkpoint(report):
    return report.get("checkpointSha256") or report.get("model", {}).get("checkpointSha256")


def head_result(development, group, bias):
    matches = [value for key, value in development["headResults"][group].items() if float(key) == float(bias)]
    if len(matches) != 1:
        raise ValueError("Each development setting must identify one actual head result.")
    return matches[0]["aggregate"]


def verify_development_reuse(development, selection, paired):
    reuse = development.get("developmentReuse")
    if not isinstance(reuse, dict) or selection.get("developmentReuse") != reuse or paired.get("developmentReuse") != reuse:
        raise ValueError("Every V3 phase must preserve the same explicit development measurement provenance.")
    if reuse.get("reportPath") != "docs/rotation_improvement/development_grid.json":
        raise ValueError("V3 must identify the actual preserved V2 development report.")
    original_path = ROOT / reuse["reportPath"]
    original = read_json(original_path)
    bindings = {"reportSha256": digest(original_path), "measurementManifestSha256": original["manifestSha256"],
                "measurementProtocolSha256": original["protocolSha256"], "measurementSourceSha256": original["sourceSha256"],
                "measurementEnvironment": original["environment"], "measurementGeneratedAtUtc": original["generatedAtUtc"]}
    if any(reuse.get(key) != value for key, value in bindings.items()):
        raise ValueError("The development reuse record differs from the exact original V2 measurement.")
    if development.get("predictionRecomputed") is not False or development.get("measuredDevelopmentSourceSha256") != original["sourceSha256"]:
        raise ValueError("V3 development must distinguish inherited measurements from new selection orchestration.")
    for key in ["headResults", "baseline"]:
        if development[key] != original[key]:
            raise ValueError("V3 must reuse every V2 development head metric and baseline exactly.")
    original_ids = {(sample["id"], sample["imageSha256"], sample["annotationSha256"]) for sample in original["samples"]}
    reused_ids = {(sample["id"], sample["imageSha256"], sample["annotationSha256"]) for sample in development["samples"]}
    if original_ids != reused_ids:
        raise ValueError("Reused development measurements must retain all original input and annotation identities.")


def verify_evidence(directory):
    names = ["development_manifest", "test_plan", "manifest", "protocol", "development_grid", "selection", "paired_test"]
    paths = {name: directory / (name + ".json") for name in names}
    data = {name: read_json(path) for name, path in paths.items()}
    hashes = {name: digest(path) for name, path in paths.items()}
    dev_manifest, test_plan, manifest, protocol, development, selection, paired = [data[name] for name in names]
    for name, report in [("development", development), ("selection", selection)]:
        if report.get("manifestSha256") != hashes["development_manifest"]:
            raise ValueError(f"{name} does not bind this exact frozen development manifest.")
    if paired.get("manifestSha256") != hashes["manifest"] or paired.get("developmentManifestSha256") != hashes["development_manifest"]:
        raise ValueError("The paired test must bind the complete acquired manifest and the original development manifest.")
    for name, report in [("development", development), ("selection", selection), ("paired test", paired)]:
        if report.get("protocolSha256") != hashes["protocol"] or report.get("testPlanSha256") != hashes["test_plan"]:
            raise ValueError(f"{name} does not bind this exact frozen protocol and pre-inference test plan.")
    if manifest.get("selection", {}).get("testPlanSha256") != hashes["test_plan"]:
        raise ValueError("The acquired full manifest must bind the frozen test plan.")
    if development.get("partition") != "development" or paired.get("partition") != "holdout":
        raise ValueError("Development selection and new paired test must be distinct partitions.")
    if selection.get("developmentReportSha256") != hashes["development_grid"]:
        raise ValueError("The selection does not bind the exact development report.")
    if paired.get("selectionSha256") != hashes["selection"]:
        raise ValueError("The paired test does not bind the frozen selection.")
    if paired.get("developmentReportSha256") != hashes["development_grid"]:
        raise ValueError("The paired test references a different development report.")
    sources = development.get("sourceSha256")
    if not isinstance(sources, dict) or not sources or selection.get("sourceSha256") != sources or paired.get("sourceSha256") != sources:
        raise ValueError("All experiment phases must bind identical recorded source files.")
    if "floorplan_backend/rotation_wall.py" not in sources:
        raise ValueError("This report requires recorded four-view Wall source evidence.")
    for filename, expected_hash in sources.items():
        path = (ROOT / filename).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected_hash:
            raise ValueError("A canonical-LF experiment source differs from the frozen run.")
    selected_profile = profile(selection["profile"])
    if profile(paired["profile"]) != selected_profile or profile(development["selected"]["profile"]) != selected_profile:
        raise ValueError("The selected development and test profiles must be identical.")
    if selected_profile["max_side"] != protocol["max_side"]:
        raise ValueError("The input size differs from the declared controlled comparison.")
    if protocol["bias_grid"] != [0, .25, .5, .75, 1] or protocol["minimum_precision"] != {"Wall": 0, "Door": 0}:
        raise ValueError("The frozen V3 grid and relative-only precision policy differ from this report's explanation.")
    if protocol["maximum_precision_drop"] != {"Wall": .05, "Door": .04}:
        raise ValueError("V3 requires the frozen stricter Door precision-drop budget of 0.04.")
    verify_development_reuse(development, selection, paired)
    official_hash = read_json(ROOT / "docs/model_inspection.json")["model"]["checkpoint_sha256"]
    if checkpoint(paired) != official_hash or checkpoint(development) != official_hash:
        raise ValueError("Both runs must identify the unchanged verified official checkpoint.")
    records = manifest["samples"]
    test_records = {record["id"]: record for record in records if record["partition"] == "holdout"}
    dev_records = [record for record in records if record["partition"] == "development"]
    frozen_dev = {record["id"]: record for record in dev_manifest["samples"]}
    planned_test = {record["id"]: record for record in test_plan["samples"]}
    samples = paired.get("samples", [])
    if len({record["id"] for record in records}) != len(records) or len(frozen_dev) != len(dev_manifest["samples"]) or len(planned_test) != len(test_plan["samples"]):
        raise ValueError("Every frozen and acquired sample ID must be unique.")
    if set(frozen_dev) != {record["id"] for record in dev_records} or set(planned_test) != set(test_records):
        raise ValueError("The complete acquired manifest must preserve the development sample and the pre-inference test identities.")
    for record in dev_records:
        if record != frozen_dev[record["id"]] or record["partition"] != "development" or record["split"] != "val":
            raise ValueError("An acquired development record differs from its original frozen identity.")
    identity_fields = ["id", "partition", "split", "official_folder", "category"]
    for sample_id, record in test_records.items():
        if any(record[field] != planned_test[sample_id][field] for field in identity_fields):
            raise ValueError("An acquired test identity differs from the plan frozen before inference.")
    if len(dev_records) != 20 or len(samples) != 20 or len(dev_records) != development.get("imageCount") or len(samples) != paired.get("imageCount") or len(samples) != len(test_records):
        raise ValueError("Reported image counts do not match the complete manifest partitions.")
    if len({sample["id"] for sample in samples}) != len(samples) or {sample["id"] for sample in samples} != set(test_records):
        raise ValueError("Both arms must cover the complete, unique paired test sample.")
    previous = read_json(ROOT / "docs/rotation_improvement/manifest.json")
    previous_hashes = {record["image_sha256"] for record in previous["samples"]} | set(previous["selection"]["excluded_previous_image_hashes"])
    previous_folders = {record["official_folder"].replace("\\", "/").strip("/") for record in previous["samples"]} | {folder.replace("\\", "/").strip("/") for folder in previous["selection"]["excluded_previous_folders"]}
    if len(previous_folders) != 83:
        raise ValueError("The third experiment must account for all 83 earlier image identities.")
    original_demo = read_json(ROOT / "floorplan_backend/provenance.json")["dataset"]["samples"]
    demo = {sample["official_folder"].replace("\\", "/").strip("/") for sample in original_demo}
    demo_hashes = {sample["files"][0]["sha256"] for sample in original_demo}
    plan_selection = test_plan["selection"]
    excluded_folders = {folder.replace("\\", "/").strip("/") for folder in plan_selection["excluded_previous_folders"]}
    if not (previous_folders | demo) <= excluded_folders or not (previous_hashes | demo_hashes) <= set(plan_selection["excluded_previous_image_hashes"]):
        raise ValueError("The frozen test plan does not exclude all previously evaluated inputs and demos.")
    if plan_selection["previous_manifest_sha256"] != digest(ROOT / "docs/rotation_improvement/manifest.json"):
        raise ValueError("The test plan references a different earlier evaluation manifest.")
    for sample in samples:
        views = sample.get("rotationViews", [])
        if [view.get("degrees") for view in views] != [0, 90, 180, 270] or any(not isinstance(view.get("seconds"), (int, float)) or not math.isfinite(view["seconds"]) or view["seconds"] < 0 for view in views):
            raise ValueError("Every actual third-test input must record four valid oriented-view timings.")
        source = test_records[sample["id"]]
        if source["split"] != "test" or sample["imageSha256"] != source["image_sha256"] or sample["annotationSha256"] != source["annotation_sha256"]:
            raise ValueError("Paired image/annotation identity differs from the official test manifest.")
        folder = sample["officialFolder"].replace("\\", "/").strip("/")
        if folder != source["official_folder"].replace("\\", "/").strip("/"):
            raise ValueError("The displayed official folder differs from the source manifest.")
        if folder in previous_folders | demo or sample["imageSha256"] in previous_hashes | demo_hashes:
            raise ValueError("A fresh test input was already evaluated by this project.")
        for group in ["rooms", "icons"]:
            if sample["baseline"][group]["classSupportPixels"] != sample["candidate"][group]["classSupportPixels"]:
                raise ValueError("The paired arms do not use identical ground-truth support.")
        for arm in ["baseline", "candidate"]:
            if not sample.get("artifacts", {}).get(arm, {}).get("colorComparison"):
                raise ValueError("Both actual comparison artifacts must be recorded for every test image.")
            image_path = Path(str(sample["artifacts"][arm]["colorComparison"]).replace("\\", "/"))
            image_path = image_path.resolve() if image_path.is_absolute() else (ROOT / image_path).resolve()
            if not image_path.is_relative_to(ROOT) or not image_path.is_file():
                raise ValueError("A paired comparison artifact is unavailable inside the repository.")
    for group in ["rooms", "icons"]:
        before = paired["baseline"]["aggregate"][group]
        after = paired["candidate"]["aggregate"][group]
        if before["classSupportPixels"] != after["classSupportPixels"]:
            raise ValueError("Aggregate paired ground-truth counts must match.")
        for field in ["classIoU", "classPrecision", "classRecall", "classSupportPixels", "classPredictedPixels", "confusionMatrix"]:
            if field not in before or field not in after:
                raise ValueError("Complete per-class metric evidence is required.")
        for arm in ["baseline", "candidate"]:
            aggregate = paired[arm]["aggregate"][group]["confusionMatrix"]
            classes = len(aggregate)
            summed = [[sum(sample[arm][group]["confusionMatrix"][i][j] for sample in samples)
                       for j in range(classes)] for i in range(classes)]
            if summed != aggregate:
                raise ValueError("Aggregate confusion counts do not equal all paired image counts.")
    for group, name, key in TARGETS:
        summary = paired["paired"][key]
        for field in ["baselineIoU", "candidateIoU", "delta", "interval", "win", "tie", "loss", "pairedDefinedImages"]:
            if field not in summary:
                raise ValueError("The paired target summary is incomplete.")
        if summary["win"] + summary["tie"] + summary["loss"] != summary["pairedDefinedImages"] or summary["pairedDefinedImages"] > len(samples):
            raise ValueError("Paired image outcome counts are inconsistent.")
        before = paired["baseline"]["aggregate"][group]["classIoU"][name]
        after = paired["candidate"]["aggregate"][group]["classIoU"][name]
        if before is not None and after is not None and abs((after - before) - summary["delta"]) > 0.000002:
            raise ValueError("The recorded paired delta disagrees with the actual aggregate target scores.")
    if paired["promotion"]["eligible"] != all(paired["promotion"]["conditions"].values()):
        raise ValueError("The promotion outcome contradicts its recorded protection conditions.")
    return data, hashes, test_records


def paired_delta(sample, group, name):
    before = sample["baseline"][group]["classIoU"].get(name)
    after = sample["candidate"][group]["classIoU"].get(name)
    return None if before is None or after is None else after - before


def explanatory_cases(samples):
    chosen, by_id = [], {}

    def add(sample, reason):
        if sample["id"] in by_id:
            by_id[sample["id"]]["reasons"].append(reason)
            return
        record = {"id": sample["id"], "reasons": [reason],
                  "baselineImage": local_image(sample["artifacts"]["baseline"]["colorComparison"]),
                  "candidateImage": local_image(sample["artifacts"]["candidate"]["colorComparison"])}
        chosen.append(record); by_id[sample["id"]] = record

    complete = [sample for sample in samples if all(paired_delta(sample, group, name) is not None for group, name, _ in TARGETS)]
    if not complete:
        raise ValueError("No image has both defined target IoUs for the explanatory gallery.")
    combined = lambda sample: sum(paired_delta(sample, group, name) for group, name, _ in TARGETS) / 2
    ordered = sorted(complete, key=lambda sample: (combined(sample), sample["id"]))
    add(ordered[-1], "Largest observed mean Wall/Door IoU change")
    add(ordered[len(ordered) // 2], "Middle observed mean Wall/Door IoU change")
    add(ordered[0], "Smallest observed mean Wall/Door IoU change (a regression only when negative)")
    for group, name, _ in TARGETS:
        defined = [sample for sample in samples if paired_delta(sample, group, name) is not None]
        add(min(defined, key=lambda sample: (paired_delta(sample, group, name), sample["id"])), f"Smallest observed {name} IoU change")
    return chosen


def load_timing(directory, data, hashes):
    path = directory / "timing.json"
    if not path.exists():
        return None
    timing = read_json(path)
    if timing.get("selectionSha256") != hashes["selection"]:
        raise ValueError("Full-call timing must bind this exact selected conservative profile.")
    records = data["development_manifest"]["samples"]
    expected = [records[index] for index in [0, 9, 19]]
    samples = timing.get("samples", [])
    if len(samples) != 3:
        raise ValueError("Full-call timing must contain the three preselected development inputs.")
    for index, (sample, source) in enumerate(zip(samples, expected)):
        if sample["id"] != source["id"] or sample["imageSha256"] != source["image_sha256"]:
            raise ValueError("Timing uses a different input from the predeclared matched development case.")
        if sample["order"] != (["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]):
            raise ValueError("The recorded full-call order must match the alternating serial timing protocol.")
        if any(not isinstance(sample[key], (int, float)) or not math.isfinite(sample[key]) or sample[key] <= 0 for key in ["baselineSeconds", "candidateSeconds"]):
            raise ValueError("Both complete-call durations must be recorded finite positive measurements.")
    before = statistics.median(sample["baselineSeconds"] for sample in samples)
    after = statistics.median(sample["candidateSeconds"] for sample in samples)
    for key, expected_value in [("baselineMedianSeconds", before), ("candidateMedianSeconds", after), ("medianRatio", after / before)]:
        if not math.isclose(timing[key], expected_value, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Full-call timing summary disagrees with its actual individual measurements.")
    hashes["timing"] = digest(path)
    return timing


def build_payload(directory):
    data, hashes, test_records = verify_evidence(directory)
    development, selection, paired = [data[name] for name in ["development_grid", "selection", "paired_test"]]
    grid = []
    for setting in development["grid"]:
        config = profile(setting["profile"])
        grid.append({**setting, "rooms": head_result(development, "rooms", config["wall_alpha"]),
                     "icons": head_result(development, "icons", config["door_bias"])})
    first = test_records[paired["samples"][0]["id"]]
    input_root = (ROOT / "floorplan_backend/data/evaluation").resolve()
    input_path = (input_root / first["image"]).resolve()
    if not input_path.is_relative_to(input_root):
        raise ValueError("The displayed original must remain in the evaluation data root.")
    if digest(input_path) != first["image_sha256"]:
        raise ValueError("The displayed original input does not match its frozen image hash.")
    previous_path = ROOT / "docs/recognition_improvement/paired_test.json"
    previous = read_json(previous_path)
    if previous["manifestSha256"] != digest(ROOT / "docs/recognition_improvement/manifest.json"):
        raise ValueError("The preserved first-experiment lesson must bind its actual first manifest.")
    second_path = ROOT / "docs/rotation_improvement/paired_test.json"
    second = read_json(second_path)
    if second["manifestSha256"] != digest(ROOT / "docs/rotation_improvement/manifest.json"):
        raise ValueError("The preserved second-experiment lesson must bind its actual second manifest.")
    timing = load_timing(directory, data, hashes)
    added_seconds = [sum(view["seconds"] for view in sample["rotationViews"][1:]) for sample in paired["samples"]]
    return {"protocol": data["protocol"], "manifestSelection": data["manifest"].get("selection", {}),
            "datasetProvenance": data["manifest"]["dataset"],
            "firstExperiment": {"paired": previous["paired"], "promotion": previous["promotion"], "sha256": digest(previous_path)},
            "secondExperiment": {"paired": second["paired"], "promotion": second["promotion"], "sha256": digest(second_path)},
            "developmentReuse": development["developmentReuse"], "timing": timing,
            "extraCompute": {"totalViews": 4, "additionalViews": 3,
            "medianAddedViewsSeconds": statistics.median(added_seconds), "minimumAddedViewsSeconds": min(added_seconds), "maximumAddedViewsSeconds": max(added_seconds),
            "scope": "Sum of the three added view timings per image: CNN, room-logit interpolation, Wall softmax, inverse rotation and transfer. Excludes original-view evidence/binding, SVG annotation, choice decoding and report export; not independent full live latency."},
            "hashes": hashes, "selection": selection, "development": {"imageCount": development["imageCount"],
            "grid": grid, "baseline": development["baseline"], "selected": development["selected"]},
            "test": paired, "cases": explanatory_cases(paired["samples"]),
            "inputImage": local_image(input_path), "inputId": first["id"],
            "visualizationNote": "Cases are chosen after all images are evaluated to illustrate higher, middle and lower paired changes. This affects only the gallery, not sampling or metrics. Compressed WebP previews are display adaptations of the recorded comparison PNGs."}


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Conservative Door and Four-View Wall Recognition</title><style>__STYLE__
.positive{color:#16705b}.negative{color:#a34427}.pair-cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.gate{font-size:20px;font-weight:700}.arm-controls{display:flex;gap:8px;margin:12px 0}.arm-controls button[aria-pressed=true]{background:#205b7e;color:white}.case-image[hidden]{display:none}.change{font-weight:700}.rule-list{padding-left:20px}.score-box{padding:18px;background:#edf4f8;border-radius:8px}.score-box code{display:block;margin:6px 0}.case-caption{margin:12px 0}.table-wrap td{min-width:78px}.table-wrap td:first-child{min-width:150px}@media(max-width:650px){.pair-cards{grid-template-columns:1fr}} </style></head><body>
<header><div class="eyebrow">EF2039 / separate third recognition experiment</div><h1>Can a stricter Door choice preserve useful gains?</h1><p>Keep the original CNN and four-view Wall method fixed. Reuse the recorded development measurements under a stricter Door precision budget, freeze the new setting, then compare it with baseline on another 20 unseen test images.</p><p class="notice warning gate" id="current-outcome" aria-live="polite"></p><p class="notice warning" id="first-experiment-lesson"></p><div class="notice">This offline page shows actual recorded evidence. It does not train or run a model in your browser, and its selectors never change the frozen test configuration.</div><p class="muted"><a href="RecognitionComparison.html">Attempt 1: rejected</a> · <a href="RotationComparison.html">Attempt 2: rejected</a> · <a href="ModelAnalysis.html">Understand the original model</a> · <a href="RoomPlanner.html">Open Room Planner</a> · <a href="https://github.com/wodoa44-dot/TermProj_infgi">Source and reproduction</a></p></header>
<nav aria-label="Comparison stages"><button data-step="input" aria-controls="input" aria-current="step">1. Fixed inputs</button><button data-step="scores" aria-controls="scores">2. Model scores</button><button data-step="adjustment" aria-controls="adjustment">3. Target adjustment</button><button data-step="cases" aria-controls="cases">4. Before &amp; after</button><button data-step="selection" aria-controls="selection">5. Development choice</button><button data-step="test" aria-controls="test">6. New paired test</button></nav>
<main><section class="step" id="input"><div class="panel"><div class="eyebrow">Control the comparison before reading the scores</div><h2>Both methods see the same image and truth.</h2><div class="grid"><div><p id="input-description"></p><div class="tiles"><div class="tile"><span>Development inputs</span><strong id="dev-count"></strong></div><div class="tile"><span>New paired test inputs</span><strong id="test-count"></strong></div><div class="tile"><span>Input side limit</span><strong id="input-side"></strong></div></div><ul class="rule-list"><li>Same image and original SVG annotation hashes.</li><li>Same official checkpoint, architecture and RGB preparation.</li><li>Same input resolution and class vocabulary.</li><li>Baseline uses the unrotated view. Candidate can use a Wall-only four-view average and a Door offset.</li></ul><p class="notice warning">“New” means not previously evaluated by this project. These remain small subsets of the published CubiCasa splits; they are not a population-representative benchmark.</p></div><figure><img id="original-image" alt="Actual first input from the new paired test manifest"><figcaption id="original-caption"></figcaption></figure></div><details open><summary>Where these input files came from</summary><p id="data-origin"></p><pre id="data-provenance"></pre></details><p class="question">Would comparing a new candidate on different houses prove that the decoder improved?</p></div></section>
<section class="step" id="scores" hidden><div class="panel"><div class="eyebrow">The pretrained neural model is unchanged</div><h2>Each pixel has competing class scores.</h2><p>CubiCasa produces 44 channels: 21 junction heatmaps, 12 room logits and 11 icon logits. This semantic exporter does not use the junction heatmaps.</p><div class="pair-cards"><div class="score-box"><h3>Room head</h3><p>Wall is local class 2 among the 12 room classes. It competes with room labels such as Kitchen, Bedroom and Background.</p></div><div class="score-box"><h3>Icon head</h3><p>Door is local class 2 among the 11 icon classes. It competes with Window, Closet, Empty and other icon labels.</p></div></div><p>Logits are raw scores, not calibrated physical-reliability probabilities. Room and icon labels are selected separately. A missed target pixel may have received a higher competing score; its correct label is established by the SVG annotation. This method runs the original resized tensor at 0, 90, 180 and 270 degrees, maps each Wall probability map back to original pixels, then averages those four maps. The baseline uses only the original orientation.</p><p class="question">Why can adding Door pixels improve recall while reducing precision?</p></div></section>
<section class="step" id="adjustment" hidden><div class="panel"><div class="eyebrow">More inference views, not new training</div><h2>Blend four aligned Wall views; adjust Door separately.</h2><div class="score-box"><code>mean Wall score = mean(original, inverse-rotated 90/180/270-degree Wall scores)</code><code>mixed Wall score = (1 - wall_alpha) × original Wall score + wall_alpha × mean Wall score</code><code>adjusted Door score = original-view Door logit + door_bias</code></div><p>The non-Wall classes retain their original relative proportions while sharing the remaining score mass. This does not ensemble the other room labels or the icon head. Alpha 0 preserves original Wall decoding; alpha 1 uses the four-view Wall mean. With alpha 0 and Door offset 0, masks and confidence arrays must match the baseline exactly. Increasing a target score can still create false positives or remove another class's pixels.</p><p class="notice warning">Four total CNN forwards mean three extra views beyond the baseline. Extra inference is a real compute cost. Averaged softmax scores are not empirically calibrated reliability probabilities.</p><label for="setting-picker">Inspect an actually evaluated development setting</label><select class="interactive-control" id="setting-picker"></select><p class="muted">This selects stored development results. It does not rerun the CNN or change the new test configuration.</p><pre id="setting-description"></pre><div class="table-wrap"><table><thead><tr><th>Target</th><th>Baseline IoU</th><th>Setting IoU</th><th>Baseline precision</th><th>Setting precision</th><th>Baseline recall</th><th>Setting recall</th></tr></thead><tbody id="setting-metrics"></tbody></table></div><p class="question">What other classes could lose pixels when Wall or Door becomes more competitive?</p></div></section>
<section class="step" id="cases" hidden><div class="panel"><div class="eyebrow">Before and after share the exact test input</div><h2>Inspect improvements and regressions.</h2><label for="case-picker">Choose a recorded paired case</label><select class="interactive-control" id="case-picker"></select><p id="case-description" aria-live="polite"></p><div class="table-wrap"><table><thead><tr><th>Target</th><th>Before IoU</th><th>After IoU</th><th>Change</th><th>Before precision</th><th>After precision</th><th>Before recall</th><th>After recall</th></tr></thead><tbody id="case-metrics"></tbody></table></div><div class="arm-controls" aria-label="Comparison image view"><button id="show-baseline" aria-pressed="true">Show baseline</button><button id="show-candidate" aria-pressed="false">Show adjusted candidate</button></div><figure><img class="case-image" id="baseline-image" alt="Actual baseline: input, predictions, SVG truth and pixel disagreement"><img class="case-image" id="candidate-image" hidden alt="Actual adjusted candidate on the same input: predictions, SVG truth and pixel disagreement"><figcaption class="case-legend">Within each view: top row Rooms, bottom row Icons. Columns: original input, prediction, original SVG truth, error pixels. Magenta is disagreement; white is agreement. The original/ground-truth inputs are shared by both views.</figcaption></figure><p class="muted" id="gallery-note"></p><p class="notice warning">A visually cleaner mask is not proof of safe door clearance, correct wall topology or a physically usable furniture layout.</p></div></section>
<section class="step" id="selection" hidden><div class="panel"><div class="eyebrow">Choose with development data only</div><h2>Freeze the candidate before the new test.</h2><p id="selection-description"></p><p class="notice" id="reuse-description"></p><details><summary>Exact inherited development measurement provenance</summary><pre id="reuse-provenance"></pre></details><pre id="selection-profile"></pre><details open><summary>The declared acceptance and selection rules</summary><pre id="protocol-rules"></pre></details><p class="notice warning">V3 predeclares maximum precision drops of 0.05 for Wall and a stricter 0.04 for Door, without absolute precision floors. It reuses V2 development scores but recalculates eligibility under the new guard. This policy was frozen before the third test. Each candidate is compared with its own same-image baseline; the three test subsets are different.</p><div class="table-wrap"><table><thead><tr><th>Wall alpha</th><th>Door bias</th><th>Wall IoU</th><th>Door IoU</th><th>Target score</th><th>Development eligible</th></tr></thead><tbody id="development-grid"></tbody></table></div><p>The third new test is not used to retune alpha or the Door offset. A declared final promotion gate can reject the fixed candidate; rejection must retain the baseline rather than search the test for a better setting.</p><p class="question">If the test result is disappointing, why should alpha and the Door offset not be adjusted using that same test?</p></div></section>
<section class="step" id="test" hidden><div class="panel"><div class="eyebrow">Actual same-image paired evaluation</div><h2>Read the result and the tradeoffs.</h2><div id="promotion-message" class="notice gate"></div><div class="table-wrap"><table><thead><tr><th>Target</th><th>Before IoU</th><th>After IoU</th><th>Change</th><th>Supplied paired interval</th><th>Image wins / ties / losses</th></tr></thead><tbody id="paired-summary"></tbody></table></div><h3>Precision, recall and target pixel counts</h3><div class="table-wrap"><table><thead><tr><th>Target / arm</th><th>Precision</th><th>Recall</th><th>True target pixels</th><th>Predicted target pixels</th><th>False-positive pixels</th><th>Missed target pixels</th></tr></thead><tbody id="target-counts"></tbody></table></div><p class="muted">Counts are pixels, not complete doors or walls. Changes are absolute percentage points, not relative percent gains. Undefined denominators stay “n/a”.</p><details open><summary>Other classes can change too</summary><div id="all-classes"></div></details><details><summary>All new-test image pairs</summary><div class="table-wrap"><table><thead><tr><th>Image / official folder</th><th>Wall before</th><th>Wall after</th><th>Wall change</th><th>Door before</th><th>Door after</th><th>Door change</th></tr></thead><tbody id="all-pairs"></tbody></table></div></details><details open><summary>Uncertainty, timing and limits</summary><div id="full-timing"></div><p id="compute-summary"></p><div id="limits"></div></details><details><summary>Frozen evidence and promotion conditions</summary><pre id="provenance"></pre></details><p class="question">Which target improved, what became worse, and how does that limit use in the planner?</p></div><div class="panel"><h3>Reproduce the report from the recorded experiment</h3><pre>python scripts/build_conservative_comparison.py</pre><p>The builder verifies the manifest, protocol, development report, frozen selection, paired input identities and checkpoint before writing this offline page. It does not run inference or tune alpha or the Door offset.</p><p><a href="https://github.com/wodoa44-dot/TermProj_infgi">Source, exact experiment commands and original report files</a></p></div></section></main>
<footer><p>CubiCasa5K dataset adaptations: CC BY-NC-SA 4.0. Model/source: CC BY-NC 4.0. Retain attribution and applicable noncommercial/share-alike terms.</p><details><summary>Attribution and redistribution notices</summary><pre>__NOTICES__</pre></details><p>Recorded four-view inference experiment, not a trained new model or a course slide deck.</p></footer>
<script>
"use strict";const DATA=__DATA__;const byId=id=>document.getElementById(id);const write=(id,value)=>byId(id).textContent=String(value);const percent=value=>typeof value==="number"&&Number.isFinite(value)?(value*100).toFixed(2)+"%":"n/a";const delta=(after,before)=>typeof after==="number"&&typeof before==="number"?after-before:null;const points=value=>typeof value==="number"&&Number.isFinite(value)?(value>=0?"+":"")+(value*100).toFixed(3)+" pp":"n/a";const count=value=>typeof value==="number"?value.toLocaleString("en-US"):"n/a";const targets=[["rooms","Wall","wall"],["icons","Door","door"]];
function row(parent,values){const tr=document.createElement("tr");for(const value of values){const td=document.createElement(parent.tagName==="THEAD"?"th":"td");if(parent.tagName==="THEAD")td.scope="col";td.textContent=String(value);tr.append(td);}parent.append(tr);return tr;}
function option(parent,value,label){const node=document.createElement("option");node.value=value;node.textContent=label;parent.append(node);}
function stage(id){if(![...document.querySelectorAll(".step")].some(s=>s.id===id))id="input";document.querySelectorAll(".step").forEach(s=>s.hidden=s.id!==id);document.querySelectorAll("nav button").forEach(b=>{if(b.dataset.step===id)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current");});history.replaceState(null,"","#"+id);}document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>stage(b.dataset.step));stage(location.hash.slice(1));
const T=DATA.test,D=DATA.development,S=DATA.selection;const firstStudy=DATA.firstExperiment,secondStudy=DATA.secondExperiment;write("first-experiment-lesson","Attempt 1 was "+(firstStudy.promotion.eligible?"accepted":"rejected")+": Wall IoU "+points(firstStudy.paired.wall.delta)+", Door IoU "+points(firstStudy.paired.door.delta)+". Attempt 2 was "+(secondStudy.promotion.eligible?"accepted":"rejected")+": Wall IoU "+points(secondStudy.paired.wall.delta)+", Door IoU "+points(secondStudy.paired.door.delta)+"; its Door precision guard failed. Both outcomes remain preserved. This third experiment retains four-view Wall inference and selects a more conservative Door setting using reused development measurements before another new test.");write("dev-count",D.imageCount);write("test-count",T.imageCount);write("input-side",S.profile.max_side+" px");write("input-description","The same "+T.imageCount+" inputs selected from the published official test split are decoded before and after adjustment. All 83 earlier image identities, including the previous three inspected test subsets and original demonstrations, are excluded. Development uses "+D.imageCount+" retained official validation inputs.");byId("original-image").src=DATA.inputImage;write("original-caption","First new-test manifest input: "+DATA.inputId+". This preview is selected by manifest order, independently of its score.");
const failedConditions=Object.entries(T.promotion.conditions).filter(([,passed])=>!passed).map(([name])=>name);const doorPrecisionDrop=T.baseline.aggregate.icons.classPrecision.Door-T.candidate.aggregate.icons.classPrecision.Door;const outcome="Third test: Wall IoU "+points(T.paired.wall.delta)+", Door IoU "+points(T.paired.door.delta)+". "+(T.promotion.eligible?"Passed the declared gate.":"Rejected by the declared gate ("+failedConditions.join(", ")+"). Retain the baseline.")+" Door precision change "+points(-doorPrecisionDrop)+"; its maximum allowed decrease was "+points(DATA.protocol.maximum_precision_drop.Door)+". This report does not deploy a change.";write("current-outcome",outcome);
const origin=DATA.datasetProvenance;write("data-origin",origin.download_method+". "+(origin.mirror_note||""));write("data-provenance",JSON.stringify({dataset:origin.name,originalRecord:origin.record,originalArchive:origin.archive_url,actualAcquisition:origin.actual_acquisition||origin.actual_acquisition_url||origin.archive_url,referenceMembersChecked:(origin.mirror_reference_checks||[]).length,scope:origin.mirror_note||"See the recorded source manifest for acquisition scope."},null,2));
let selectedIndex=0;D.grid.forEach((g,index)=>{option(byId("setting-picker"),index,"Wall alpha "+g.profile.wall_alpha+", Door "+g.profile.door_bias+(g.eligible?" / eligible":" / not eligible"));if(g.profile.wall_alpha===S.profile.wall_alpha&&g.profile.door_bias===S.profile.door_bias)selectedIndex=index;row(byId("development-grid"),[g.profile.wall_alpha,g.profile.door_bias,percent(g.rooms.classIoU.Wall),percent(g.icons.classIoU.Door),percent(g.targetScore),g.eligible?"Yes":"No"]);});byId("setting-picker").value=selectedIndex;
function settingView(){const g=D.grid[Number(byId("setting-picker").value)];write("setting-description",JSON.stringify({recordedProfile:g.profile,developmentEligible:g.eligible,recordedConditions:g.conditions},null,2));byId("setting-metrics").replaceChildren();for(const [group,name] of targets){const before=D.baseline.aggregate[group],after=g[group];row(byId("setting-metrics"),[name,percent(before.classIoU[name]),percent(after.classIoU[name]),percent(before.classPrecision[name]),percent(after.classPrecision[name]),percent(before.classRecall[name]),percent(after.classRecall[name])]);}}byId("setting-picker").onchange=settingView;settingView();
DATA.cases.forEach((c,index)=>option(byId("case-picker"),index,c.id+" / "+c.reasons.join("; ")));function imageArm(arm){byId("baseline-image").hidden=arm!=="baseline";byId("candidate-image").hidden=arm!=="candidate";byId("show-baseline").setAttribute("aria-pressed",arm==="baseline");byId("show-candidate").setAttribute("aria-pressed",arm==="candidate");}byId("show-baseline").onclick=()=>imageArm("baseline");byId("show-candidate").onclick=()=>imageArm("candidate");function caseView(){const c=DATA.cases[Number(byId("case-picker").value)],s=T.samples.find(s=>s.id===c.id);write("case-description",s.id+" / "+s.officialFolder+". "+c.reasons.join("; "));byId("case-metrics").replaceChildren();for(const [group,name] of targets){const b=s.baseline[group],a=s.candidate[group];row(byId("case-metrics"),[name,percent(b.classIoU[name]),percent(a.classIoU[name]),points(delta(a.classIoU[name],b.classIoU[name])),percent(b.classPrecision[name]),percent(a.classPrecision[name]),percent(b.classRecall[name]),percent(a.classRecall[name])]);}byId("baseline-image").src=c.baselineImage;byId("candidate-image").src=c.candidateImage;}byId("case-picker").onchange=caseView;caseView();write("gallery-note",DATA.visualizationNote);
write("selection-description","The candidate was frozen at "+S.frozen_at_utc+" using development evidence only. Its report hash is bound into the new paired test. The architecture, checkpoint and original input size were not changed; the candidate adds three orthogonal views for Wall evidence.");write("selection-profile",JSON.stringify(S.profile,null,2));write("reuse-description","These are the exact previously measured V2 development head results. No new development CNN forwards or timing measurements were performed for this third selection. Eligibility and the fixed profile were recalculated under the stricter Door precision budget before the third test.");write("reuse-provenance",JSON.stringify(DATA.developmentReuse,null,2));write("protocol-rules",JSON.stringify(DATA.protocol,null,2));write("promotion-message",outcome);
for(const [group,name,key] of targets){const p=T.paired[key];row(byId("paired-summary"),[name,percent(p.baselineIoU),percent(p.candidateIoU),points(p.delta),p.interval?points(p.interval.lower)+" to "+points(p.interval.upper):"Not recorded",p.win+" / "+p.tie+" / "+p.loss+" ("+p.pairedDefinedImages+" defined pairs)"]);for(const arm of ["baseline","candidate"]){const m=T[arm].aggregate[group],index=Object.keys(m.classIoU).indexOf(name),tp=m.confusionMatrix[index][index],support=m.classSupportPixels[name],predicted=m.classPredictedPixels[name];row(byId("target-counts"),[name+" / "+arm,percent(m.classPrecision[name]),percent(m.classRecall[name]),count(support),count(predicted),count(predicted-tp),count(support-tp)]);}}
for(const [group,title] of [["rooms","Room classes"],["icons","Icon classes"]]){const box=byId("all-classes"),h=document.createElement("h3");h.textContent=title;const b=T.baseline.aggregate[group],a=T.candidate.aggregate[group],summary=document.createElement("p");summary.className="muted";summary.textContent="Pooled mIoU: "+percent(b.meanIoU)+" before / "+percent(a.meanIoU)+" after; change "+points(delta(a.meanIoU,b.meanIoU))+". Same truth, same images.";const wrap=document.createElement("div");wrap.className="table-wrap";const table=document.createElement("table"),thead=document.createElement("thead"),tbody=document.createElement("tbody");row(thead,["Class","IoU before","IoU after","Change","Precision before","Precision after","Recall before","Recall after"]);for(const name of Object.keys(b.classIoU))row(tbody,[name,percent(b.classIoU[name]),percent(a.classIoU[name]),points(delta(a.classIoU[name],b.classIoU[name])),percent(b.classPrecision[name]),percent(a.classPrecision[name]),percent(b.classRecall[name]),percent(a.classRecall[name])]);table.append(thead,tbody);wrap.append(table);box.append(h,summary,wrap);}
for(const s of T.samples)row(byId("all-pairs"),[s.id+" / "+s.officialFolder,percent(s.baseline.rooms.classIoU.Wall),percent(s.candidate.rooms.classIoU.Wall),points(delta(s.candidate.rooms.classIoU.Wall,s.baseline.rooms.classIoU.Wall)),percent(s.baseline.icons.classIoU.Door),percent(s.candidate.icons.classIoU.Door),points(delta(s.candidate.icons.classIoU.Door,s.baseline.icons.classIoU.Door))]);
write("compute-summary","Four CNN views in total, three added beyond baseline. Across these test inputs, the median sum of the three added view timings was "+DATA.extraCompute.medianAddedViewsSeconds.toFixed(3)+" s (range "+DATA.extraCompute.minimumAddedViewsSeconds.toFixed(3)+"–"+DATA.extraCompute.maximumAddedViewsSeconds.toFixed(3)+" s). "+DATA.extraCompute.scope);
const fullTiming=document.createElement("p");fullTiming.className="notice";if(DATA.timing){fullTiming.textContent="Measured full prediction calls after shared-CNN warmup (one original-view prediction): baseline median "+DATA.timing.baselineMedianSeconds.toFixed(3)+" s; four-view candidate median "+DATA.timing.candidateMedianSeconds.toFixed(3)+" s; ratio "+DATA.timing.medianRatio.toFixed(2)+"×. These are three matched development cases, one call per arm, with alternating serial order. The full candidate path was not separately warmed. "+DATA.timing.scope;byId("full-timing").append(fullTiming);const rawTiming=document.createElement("pre");rawTiming.textContent=JSON.stringify(DATA.timing,null,2);byId("full-timing").append(rawTiming);}else{fullTiming.textContent="Independent full-call baseline versus four-view candidate timing is pending. Added-view components below do not establish an end-to-end speed ratio.";byId("full-timing").append(fullTiming);}
const limitations=["All aggregate differences use the same new paired images and original SVG truth. Baseline and candidate use the same original-view evidence; the candidate additionally consumes three rotated Wall views. Aggregate metrics pool confusion counts; they are not averages of image scores.","The supplied intervals use paired image resampling: the same sampled image indices are used for both arms. They describe this fixed subset, not population-wide confidence coverage. Intervals can include zero; inspect the range rather than only its sign.","IoU is defined for nonempty truth-or-prediction union. Undefined precision/recall and unmatched undefined paired metrics remain explicit; image win/tie/loss counts refer only to the reported defined pairs.","Rotation averaging and alpha blending change Wall decoding without changing CNN weights; the Door offset uses original-view logits. Averaged or softmax-derived scores are not calibrated physical-reliability confidence. Thin walls, door swings, topology and layout safety still require review."];for(const text of limitations){const p=document.createElement("p");p.textContent=text;byId("limits").append(p);}const timing=document.createElement("pre");timing.textContent=JSON.stringify(T.runtime,null,2);byId("limits").append(timing);write("provenance",JSON.stringify({hashes:DATA.hashes,frozenSelection:S,promotion:T.promotion,manifestSelection:DATA.manifestSelection,datasetProvenance:DATA.datasetProvenance,pairedSummary:T.paired,extraCompute:DATA.extraCompute,firstExperiment:DATA.firstExperiment,secondExperiment:DATA.secondExperiment,developmentReuse:DATA.developmentReuse,timing:DATA.timing},null,2));
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--output", type=Path, default=ROOT / "ConservativeComparison.html")
    args = parser.parse_args()
    try:
        payload = build_payload(args.directory.resolve())
        style = re.search(r"<style>(.*?)</style>", MODEL_PAGE, re.S).group(1)
        data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        notices = html.escape((ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8"))
        page = PAGE.replace("__STYLE__", style, 1).replace("__NOTICES__", notices, 1).replace("__DATA__", data, 1)
        if re.search(r'<script[^>]+src=|<link[^>]+rel=["\']stylesheet', page):
            raise ValueError("The comparison must not depend on external scripts or stylesheets.")
        args.output.write_text(page, encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Conservative comparison not built: {error}\n")
    print(json.dumps({"file": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": digest(args.output), "embedded_paired_cases": len(payload["cases"]),
                      "paired_test_images": payload["test"]["imageCount"], "external_runtime_dependencies": False}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
