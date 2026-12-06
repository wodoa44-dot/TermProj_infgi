"""Select rotation-assisted Wall blending and Door offsets on development.

Every before/after pair shares the same image, checkpoint, 768 input, full
resolution logits and SVG truth. No holdout-based tuning or training occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import time

import numpy as np

from .evaluate import (ROOT, load_manifest, load_ground_truth, confusion_matrix_checked,
    metrics_from_confusion, aggregate_confusions, sha256_file, export_artifacts, _environment)
from .inference import ROOM_NAMES, ICON_NAMES

DIRECTORY = ROOT / "docs/rotation_improvement"


def source_hashes():
    from .inference import VENDOR_ROOT
    paths=[Path(__file__),Path(__file__).with_name("prepare_rotation.py"),Path(__file__).with_name("rotation_wall.py"),Path(__file__).with_name("refine_inference.py"),
        Path(__file__).with_name("inference.py"),Path(__file__).with_name("evaluate.py"),
        VENDOR_ROOT/"floortrans/loaders/house.py",VENDOR_ROOT/"floortrans/loaders/svg_utils.py"]
    import hashlib
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}


def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def non_target_mean(metric):
    values = [v for i, v in enumerate(metric["classIoU"].values()) if i not in (0, 2) and v is not None]
    return sum(values) / len(values) if values else None


def conditions(baseline, candidate, protocol, require_gain=True):
    checks = {}
    for head, label in (("rooms", "Wall"), ("icons", "Door")):
        before, after = baseline[head], candidate[head]
        gain = after["classIoU"][label] - before["classIoU"][label]
        checks[label + "Gain"] = gain >= protocol["minimum_development_gain"][label] if require_gain else gain > 0
        precision = after["classPrecision"][label]
        checks[label + "Precision"] = precision is not None and precision >= max(protocol["minimum_precision"][label], before["classPrecision"][label] - protocol["maximum_precision_drop"][label])
        checks[label + "NonTargetBudget"] = non_target_mean(after) >= non_target_mean(before) - protocol["maximum_non_target_miou_drop"]
    return checks


def paired_delta(before_matrices, after_matrices, class_id=2, repetitions=1000, seed=2039):
    """Resample matched image indices, then difference the two pooled IoUs."""
    before, after = np.asarray(before_matrices, dtype=np.int64), np.asarray(after_matrices, dtype=np.int64)
    if before.shape != after.shape or before.ndim != 3 or not len(before) or before.shape[1] != before.shape[2] or not 0 <= class_id < before.shape[1] or np.any(before < 0) or np.any(after < 0):
        raise ValueError("Paired nonnegative confusion stacks must have identical square shapes")
    def iou(matrix):
        tp = int(matrix[class_id, class_id]); union = int(matrix[class_id].sum() + matrix[:, class_id].sum() - tp)
        return tp / union if union else None
    b, a = iou(before.sum(axis=0)), iou(after.sum(axis=0))
    per_image = [(iou(x), iou(y)) for x, y in zip(before, after)]
    differences = [y-x for x, y in per_image if x is not None and y is not None]
    rng = np.random.default_rng(seed); sampled = []
    for _ in range(repetitions):
        indices = rng.integers(0, len(before), len(before))
        x, y = iou(before[indices].sum(axis=0)), iou(after[indices].sum(axis=0))
        if x is not None and y is not None:
            sampled.append(y-x)
    return {"baselineIoU": b, "candidateIoU": a, "delta": a-b if a is not None and b is not None else None,
        "interval": {"lower": float(np.percentile(sampled, 2.5)) if sampled else None,
                     "upper": float(np.percentile(sampled, 97.5)) if sampled else None,
                     "definedReplicates": len(sampled)}, "repetitions": repetitions, "seed": seed,
        "pairedDefinedImages": len(differences), "undefinedPairedImages": len(before)-len(differences),
        "win": sum(d > 1e-12 for d in differences), "tie": sum(abs(d) <= 1e-12 for d in differences),
        "loss": sum(d < -1e-12 for d in differences),
        "scope": "Matched-image percentile bootstrap of pooled IoU differences; descriptive for this fixed small subset, not population or instance-detection accuracy"}


def evidence_for(record, data_root, cache_dir=None):
    from .rotation_wall import compute_rotation_evidence
    if cache_dir is not None: raise ValueError("Rotation evaluation streams one image at a time; dense cache persistence is disabled")
    image = data_root / record["image"]
    return compute_rotation_evidence(image,max_side=768),False


def development(directory=DIRECTORY, data_root=ROOT/"floorplan_backend/data/evaluation", cache_dir=None):
    from .rotation_wall import decode_rotation as decode_evidence
    directory, data_root = Path(directory), Path(data_root).resolve()
    if (directory/"selection.json").exists():
        raise FileExistsError("Development selection is frozen; reproduce in a new output directory")
    manifest_path, protocol_path = directory/"development_manifest.json", directory/"protocol.json"
    manifest, records = load_manifest(manifest_path, data_root, "development")
    protocol = json.loads(protocol_path.read_text()); grid = protocol["bias_grid"]
    legacy = json.loads((ROOT/"docs/model_evaluation/development_768.json").read_text())
    originals = {s["id"]: s for s in legacy["samples"]}
    samples = []; binding = None
    progress = data_root/"rotation_development_progress.json"
    manifest_hash, protocol_hash = sha256_file(manifest_path), sha256_file(protocol_path)
    sources=source_hashes()
    for record in records:
        evidence, hit = evidence_for(record, data_root, cache_dir); binding = evidence["binding"]
        from PIL import Image
        reference=None
        for head, field in (("rooms","room"),("icons","icon")):
            historical=ROOT/"floorplan_backend/data/evaluation/results/dev768"/(record["id"]+"_predicted"+("Rooms" if head=="rooms" else "Icons")+".png")
            if historical.is_file():
                with Image.open(historical) as saved: reference_mask=np.asarray(saved).copy()
            else:
                from .inference import predict_masks
                if reference is None: reference=predict_masks(data_root/record["image"],max_side=768)
                reference_mask=reference[field+"_mask"]
            if not np.array_equal(reference_mask,evidence[field+"_baseline_mask"]):
                raise ValueError("Zero-bias mask differs pixel-by-pixel from the retained actual baseline")
        del reference
        width, height = evidence["image"].size
        truth = load_ground_truth(data_root/record["annotation"], height, width)
        options = {}
        for bias in grid:
            result = decode_evidence(evidence, wall_alpha=bias, door_bias=bias)
            metrics = {head: metrics_from_confusion(confusion_matrix_checked(truth[i], result[head[:-1]+"_mask"] if head=="rooms" else result["icon_mask"], len(names)), names)
                       for i, (head, names) in enumerate((("rooms", ROOM_NAMES), ("icons", ICON_NAMES)))}
            if bias == 0:
                for head in ("rooms", "icons"):
                    if metrics[head]["confusionMatrix"] != originals[record["id"]][head]["confusionMatrix"]:
                        raise ValueError("Zero-bias baseline differs from the retained actual 768 evaluation")
            options[format(bias, "g")] = metrics
            del result
        samples.append({"id": record["id"], "officialFolder": record["official_folder"],
            "imageSha256": record["image_sha256"], "annotationSha256": record["annotation_sha256"],
            "variants": options, "evidenceBinding": binding, "runtime": evidence["inference"], "rotationViews":evidence["rotation_view_timings"],"cacheHit": hit,"baselineMasksExact":True})
        write_json(progress, {"manifestSha256": manifest_hash, "protocolSha256": protocol_hash, "samples": samples})
        print(f"Development score grid: {record['id']} ({len(samples)}/{len(records)}); zero-bias baseline exact", flush=True)
        del evidence, truth
    heads = {}
    for head, names in (("rooms", ROOM_NAMES), ("icons", ICON_NAMES)):
        heads[head] = {format(b, "g"): {"aggregate": aggregate_confusions([s["variants"][format(b, "g")][head]["confusionMatrix"] for s in samples], names),
            "perImage": [{"id": s["id"], "metrics": s["variants"][format(b, "g")][head]} for s in samples]} for b in grid}
    baseline = {h: heads[h]["0"]["aggregate"] for h in heads}; combinations = []
    for wall, door in itertools.product(grid, repeat=2):
        candidate = {"rooms": heads["rooms"][format(wall,"g")]["aggregate"], "icons": heads["icons"][format(door,"g")]["aggregate"]}
        checks = conditions(baseline, candidate, protocol)
        combinations.append({"profile": {"max_side": 768, "wall_alpha": wall, "door_bias": door},
            "conditions": checks, "eligible": all(checks.values()),
            "targetScore": (candidate["rooms"]["classIoU"]["Wall"]+candidate["icons"]["classIoU"]["Door"])/2})
    eligible = [c for c in combinations if c["eligible"]]
    best = max(eligible, key=lambda c:(c["targetScore"],-abs(c["profile"]["wall_alpha"])-abs(c["profile"]["door_bias"]))) if eligible else None
    selected_profile = best["profile"] if best else {"max_side":768,"wall_alpha":0,"door_bias":0}
    selected_metrics = {"rooms": heads["rooms"][format(selected_profile["wall_alpha"],"g")]["aggregate"],
                        "icons": heads["icons"][format(selected_profile["door_bias"],"g")]["aggregate"]}
    report = {"schemaVersion":1,"partition":"development","generatedAtUtc":datetime.now(timezone.utc).isoformat(),
        "imageCount":len(samples),"manifestSha256":manifest_hash,"protocolSha256":protocol_hash,
        "checkpointSha256":binding["checkpointSha256"],"sourceBinding":binding,"sourceSha256":sources,"sourceHashFormat":"Python canonical LF",
        "testPlanSha256":sha256_file(directory/"test_plan.json"),"environment":_environment(),
        "headResults":heads,"grid":combinations,"baseline":{"aggregate":baseline},
        "selected":{"profile":selected_profile,"aggregate":selected_metrics,"conditions":best["conditions"] if best else {},"eligible":bool(best)},
        "samples":samples,"baselineEquivalence":"All 20 zero-bias room/icon masks and confusion matrices exactly match retained development_768 results",
        "runtimeScope":"Four orthogonal CNN views per image. Baseline uses the unchanged unrotated view; candidate adds rotation consensus. Grid decoding is not live end-to-end latency; extra compute is measured separately."}
    output = directory/"development_grid.json"; write_json(output,report)
    selection = {"partition":"development","frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "manifestSha256":manifest_hash,"protocolSha256":protocol_hash,"developmentReportSha256":sha256_file(output),
        "testPlanSha256":sha256_file(directory/"test_plan.json"),"sourceSha256":sources,
        "profile":selected_profile,"eligible":bool(best),"rationale":"Highest equal target IoU satisfying every predeclared precision and true non-target budget; no fresh-test inference consulted"}
    path = directory/"selection.json"
    if path.exists(): raise FileExistsError("Do not overwrite a frozen selection")
    write_json(path,selection)
    print(json.dumps(report["selected"],indent=2),flush=True)


def paired_test(directory=DIRECTORY,data_root=ROOT/"floorplan_backend/data/evaluation",cache_dir=None):
    from .rotation_wall import decode_rotation as decode_evidence
    directory,data_root=Path(directory),Path(data_root).resolve()
    if (directory/"paired_test.json").exists():
        raise FileExistsError("Paired test is frozen; reproduce in a new output directory")
    selection_path=directory/"selection.json";selection=json.loads(selection_path.read_text())
    manifest_path,protocol_path=directory/"manifest.json",directory/"protocol.json"
    if selection["manifestSha256"]!=sha256_file(directory/"development_manifest.json") or selection["protocolSha256"]!=sha256_file(protocol_path) or selection["developmentReportSha256"]!=sha256_file(directory/"development_grid.json") or selection["sourceSha256"]!=source_hashes() or selection["testPlanSha256"]!=sha256_file(directory/"test_plan.json"):
        raise ValueError("Frozen development evidence changed")
    if not selection["eligible"]: raise ValueError("No development improvement passed; do not evaluate or promote a false improvement")
    _,records=load_manifest(manifest_path,data_root,"holdout");protocol=json.loads(protocol_path.read_text());profile=selection["profile"]
    samples=[];matrices={side:{head:[] for head in ("rooms","icons")} for side in ("baseline","candidate")}
    for record in records:
        evidence,hit=evidence_for(record,data_root,cache_dir);width,height=evidence["image"].size
        truth=load_ground_truth(data_root/record["annotation"],height,width)
        sample={"id":record["id"],"officialFolder":record["official_folder"],"imageSha256":record["image_sha256"],
            "annotationSha256":record["annotation_sha256"],"artifacts":{},"evidenceBinding":evidence["binding"],"sharedInference":evidence["inference"],"rotationViews":evidence["rotation_view_timings"],"cacheHit":hit}
        for side,biases in (("baseline",{"wall_alpha":0,"door_bias":0}),("candidate",{"wall_alpha":profile["wall_alpha"],"door_bias":profile["door_bias"]})):
            started=time.perf_counter();result=decode_evidence(evidence,**biases);sample.setdefault("decodeSeconds",{})[side]=time.perf_counter()-started
            sample[side]={}
            for i,(head,names) in enumerate((("rooms",ROOM_NAMES),("icons",ICON_NAMES))):
                matrix=confusion_matrix_checked(truth[i],result["room_mask" if head=="rooms" else "icon_mask"],len(names));matrices[side][head].append(matrix)
                sample[side][head]=metrics_from_confusion(matrix,names)
            sample["artifacts"][side]=export_artifacts(data_root/"results/rotation"/side,record["id"],result["image"],result["room_mask"],result["icon_mask"],*truth)
            del result
        sample["targetDelta"]={}
        for head,label,key in (("rooms","Wall","wall"),("icons","Door","door")):
            before,after=sample["baseline"][head],sample["candidate"][head]
            delta=lambda field: after[field][label]-before[field][label] if after[field][label] is not None and before[field][label] is not None else None
            sample["targetDelta"][key]={"baselineIoU":before["classIoU"][label],"candidateIoU":after["classIoU"][label],
                "delta":delta("classIoU"),"precisionDelta":delta("classPrecision"),"recallDelta":delta("classRecall")}
        samples.append(sample);print(f"Paired new-test comparison: {record['id']} ({len(samples)}/{len(records)})",flush=True);del evidence,truth
    aggregate={side:{head:aggregate_confusions(matrices[side][head],names) for head,names in (("rooms",ROOM_NAMES),("icons",ICON_NAMES))} for side in matrices}
    checks=conditions(aggregate["baseline"],aggregate["candidate"],protocol,require_gain=False)
    report={"schemaVersion":1,"partition":"holdout","generatedAtUtc":datetime.now(timezone.utc).isoformat(),"imageCount":len(samples),
        "manifestSha256":sha256_file(manifest_path),"protocolSha256":sha256_file(protocol_path),"selectionSha256":sha256_file(selection_path),
        "developmentManifestSha256":selection["manifestSha256"],"testPlanSha256":selection["testPlanSha256"],"sourceSha256":source_hashes(),
        "developmentReportSha256":selection["developmentReportSha256"],"profile":profile,"checkpointSha256":samples[0]["evidenceBinding"]["checkpointSha256"],
        "baseline":{"aggregate":aggregate["baseline"]},"candidate":{"aggregate":aggregate["candidate"]},"samples":samples,
        "paired":{label:paired_delta(matrices["baseline"][head],matrices["candidate"][head]) for head,label in (("rooms","wall"),("icons","door"))},
        "promotion":{"eligible":all(checks.values()),"conditions":checks,"scope":"Observed fixed new-test subset, not guaranteed general improvement or physical safety"},
        "runtime":{"scope":"Baseline comes from original view; candidate uses four-view wall consensus on the identical image, checkpoint and input limit. Decode timings omit extra CNN views, so a separate complete-call timing report is required."},"environment":_environment()}
    write_json(directory/"paired_test.json",report);print(json.dumps({"paired":report["paired"],"promotion":report["promotion"]},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("phase",choices=("development","test"))
    parser.add_argument("--directory",type=Path,default=DIRECTORY);parser.add_argument("--data-root",type=Path,default=ROOT/"floorplan_backend/data/evaluation")
    parser.add_argument("--cache-dir",type=Path)
    args=parser.parse_args();(development if args.phase=="development" else paired_test)(args.directory,args.data_root,args.cache_dir)


if __name__=="__main__": main()
