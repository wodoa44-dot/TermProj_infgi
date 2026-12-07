"""Evaluate graph-constrained wall restoration with unchanged neural evidence.

Select fragment handling using development only. Freeze complete sources and
records before evaluating the same reused-test partition. Retain rejected
profiles, exact historical masks and every per-image loss.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from .evaluate import load_ground_truth, load_manifest, sha256_file
from .evaluate_structure import gates
from .evaluate_topology import read, write, complete_aggregate
from .evaluate_fragments import source_hashes as prototype_sources
from .structure_evidence import cached_evidence, canonical_sha
from .structure_metrics import assess_masks
from .topology_decoder import decode_topology
from .fragment_decoder import prepare_fragments, decode_fragments
from .centerline_decoder import decode_centerline

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/centerline_improvement"


def source_hashes():
    paths = ("floorplan_backend/centerline_decoder.py", "floorplan_backend/evaluate_centerline.py",
             "floorplan_backend/fragment_noise.py", "scripts/diagnose_fragment_noise.py")
    return {**prototype_sources(), **{name: canonical_sha(ROOT / name) for name in paths}}


def profiles():
    return [{"rule": rule, "distance": distance, "budget": budget, "two_ended": two}
            for rule, distance, budget, two in itertools.product(
                ("neural", "combined"), (3, 9), ("separate", "total"), (False, True))]


def identifier(method, profile=None):
    return (method if method != "graph_guarded" else
            f"{method}/{profile['rule']}/d{profile['distance']}/{profile['budget']}/two{int(profile['two_ended'])}")


def task_gates(candidate, reference, protocol):
    target = protocol["taskTarget"]
    return {"centerlineImproved": candidate["centerlineF1"] - reference["centerlineF1"] >= target["centerlineF1MinimumDelta"],
            "junctionMaintained": candidate["junctionF1"] >= reference["junctionF1"],
            "wallIoUWithinBudget": candidate["wallIoU"] - reference["wallIoU"] >= target["wallIoUMinimumDelta"],
            "openingMasksUnchanged": candidate["allOpeningMasksUnchanged"],
            "noNewWallInsidePredictedOpenings": candidate["newWallPixelsInsidePredictedOpenings"] == 0}


def decode(evidence, image, method, profile=None, prepared=None):
    if method == "baseline":
        return evidence
    if method == "previous_v2":
        return decode_topology(evidence, image, max_gap=6, cleanup=False, ensemble=True)
    if method == "keep_all":
        return decode_fragments(evidence, image, rule="keep_all", distance=3, attach=False, prepared=prepared)
    if method == "evidence_only":
        fixed = read(ROOT / "docs/fragment_improvement/selection.json")["selected"]["profile"]
        return decode_fragments(evidence, image, **fixed, prepared=prepared)
    return decode_centerline(evidence, image, **profile,
                             use_guard=method != "without_graph_guard", prepared=prepared)


def joint_progress(candidate, reference, protocol):
    return (candidate["centerlineF1"] > reference["centerlineF1"]
            and candidate["junctionF1"] >= reference["junctionF1"]
            and candidate["wallIoU"] - reference["wallIoU"] >= protocol["taskTarget"]["wallIoUMinimumDelta"]
            and candidate["allOpeningMasksUnchanged"]
            and candidate["newWallPixelsInsidePredictedOpenings"] == 0)


def aggregate(rows):
    result = complete_aggregate(rows)
    for key, summary in result.items():
        values = [row for row in rows if row["profileId"] == key]
        summary["fragmentCounts"] = {name: sum(row["fragmentCounts"].get(name, 0) for row in values)
                                     for name in ("reviewed", "retained", "removed", "attached")}
        summary["recoveryVsPrevious"] = {name: sum(row["recoveryVsPrevious"][name] for row in values)
                                         for name in values[0]["recoveryVsPrevious"]}
    return result


def select(report, output):
    if output.exists():
        raise ValueError("Preserve the existing selection")
    protocol = read(DIRECTORY / "protocol.json")
    reference = report["aggregate"]["previous_v2"]
    options = [item for item in report["aggregate"].values() if item["method"] == "graph_guarded"]
    chosen = max(options, key=lambda item: (all(task_gates(item, reference, protocol).values()),
                                           joint_progress(item, reference, protocol), item["centerlineF1"], item["junctionF1"], item["wallIoU"]))
    record = {"schemaVersion": 4, "frozenAtUtc": datetime.now(timezone.utc).isoformat(),
              "sourceSha256": report["sourceSha256"], "developmentReportSha256": sha256_file(output.parent / "development.json"),
              **{key: report[key] for key in ("manifestSha256", "protocolSha256", "diagnosisSha256", "prototypeSelectionSha256")},
              "selected": {"profile": chosen["profile"], "developmentMetrics": chosen,
                           "taskGates": task_gates(chosen, reference, protocol),
                           "jointProgress": joint_progress(chosen, reference, protocol),
                           "originalDeploymentGates": gates(chosen, report["aggregate"]["baseline"], protocol)},
              "scope": "Development-only joint selection; original deployment thresholds remain unchanged. Regression is reused, not unseen."}
    write(output, record)
    return record


def paired(rows):
    image_ids = sorted({row["id"] for row in rows})
    lookup = {(row["id"], row["method"]): row["metrics"] for row in rows}
    result = {}
    for reference in ("baseline", "previous_v2"):
        deltas = {"wallIoU": [], "centerlineF1": [], "junctionF1": []}
        for image_id in image_ids:
            before, after = lookup[image_id, reference], lookup[image_id, "graph_guarded"]
            deltas["wallIoU"].append(after["wallIoU"] - before["wallIoU"])
            for key, measure in (("centerlineF1", "centerline"), ("junctionF1", "junctions")):
                deltas[key].append(after["structure"]["0.01"][measure]["f1"] - before["structure"]["0.01"][measure]["f1"])
        indices = np.random.default_rng(2039).integers(0, len(image_ids), (2000, len(image_ids)))
        result[reference] = {key: {"imageDeltas": values, "meanImageDelta": float(np.mean(values)),
                                  "wins": int((np.asarray(values) > 1e-12).sum()),
                                  "ties": int((np.abs(values) <= 1e-12).sum()),
                                  "losses": int((np.asarray(values) < -1e-12).sum()),
                                  "descriptiveBootstrap95": np.quantile(np.asarray(values)[indices].mean(axis=1), [0.025, 0.975]).tolist()}
                             for key, values in deltas.items()}
    return {"imageOrder": image_ids, "comparisons": result,
            "scope": "Fixed convenience images; paired mean-image deltas and 2000 seed-2039 bootstrap intervals, not unseen-population guarantees or pooled-IoU intervals."}


def run(partition, output):
    journal = output.with_suffix(".ndjson")
    if output.exists() or journal.exists():
        raise ValueError("Existing outputs are immutable; choose a fresh path")
    bindings = source_hashes()
    manifest, samples = load_manifest(DIRECTORY / "manifest.json", ROOT / "floorplan_backend/data/evaluation", partition)
    protocol = read(DIRECTORY / "protocol.json")
    selection = None
    if partition == "holdout":
        selection = read(DIRECTORY / "selection.json")
        if selection["sourceSha256"] != bindings:
            raise ValueError("Frozen decoder/source changed")
        for key, name in (("developmentReportSha256", "development.json"), ("manifestSha256", "manifest.json"),
                          ("protocolSha256", "protocol.json"), ("diagnosisSha256", "diagnosis.json"),
                          ("prototypeSelectionSha256", "../fragment_improvement/selection.json")):
            if selection[key] != sha256_file(DIRECTORY / name):
                raise ValueError("Frozen record changed: " + name)
    output.parent.mkdir(parents=True, exist_ok=True)
    journal.touch()
    rows, model_records = [], []
    for sample in samples:
        image_path, svg_path = [ROOT / manifest["dataRoot"] / sample[key] for key in ("image", "annotation")]
        if sha256_file(image_path) != sample["image_sha256"] or sha256_file(svg_path) != sample["annotation_sha256"]:
            raise ValueError("Frozen PNG/SVG changed")
        evidence = cached_evidence(image_path, ROOT / ".cache/structure-evidence")
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        prepared = prepare_fragments(evidence, image)
        previous = decode(evidence, image, "previous_v2")
        height, width = evidence["room_mask"].shape
        truth_rooms, truth_icons = load_ground_truth(svg_path, height, width)
        cases = [("baseline", None), ("previous_v2", None), ("keep_all", None), ("evidence_only", None)]
        cases += [("graph_guarded", profile) for profile in (profiles() if selection is None else [selection["selected"]["profile"]])]
        if selection is not None:
            cases.append(("without_graph_guard", selection["selected"]["profile"]))
        for method, profile in cases:
            started = time.perf_counter()
            prediction = previous if method == "previous_v2" else decode(evidence, image, method, profile, prepared)
            seconds = time.perf_counter() - started
            measured = assess_masks(prediction["room_mask"], prediction["icon_mask"], truth_rooms, truth_icons,
                                    evidence["metadata"]["workSize"], evidence)
            before, after, truth = evidence["room_mask"] == 2, prediction["room_mask"] == 2, truth_rooms == 2
            added, removed = after & ~before, before & ~after
            restored = after & (previous["room_mask"] != 2) & before
            graph = prediction.get("graph", {})
            row = {"id": sample["id"], "method": method, "profileId": identifier(method, profile), "profile": profile,
                   "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                   "decodeSeconds": seconds, "timingScope": "Profile decode from shared prepared features; previous_v2 prepared once and reused; not an equal-compute benchmark",
                   "metrics": measured,
                   "editAttribution": {"addedTrueWall": int((added & truth).sum()), "addedFalseWall": int((added & ~truth).sum()),
                                       "removedTrueWall": int((removed & truth).sum()), "removedFalseWall": int((removed & ~truth).sum())},
                   "graphCounts": {"addedWallPixels": int(added.sum()), "removedWallPixels": int(removed.sum()),
                                   "acceptedHawpLines": graph.get("acceptedHawpLines", 0)},
                   "fragmentCounts": graph.get("fragmentCounts", {}),
                   "recoveryVsPrevious": {"restoredTrueWallPixels": int((restored & truth).sum()),
                                          "restoredFalseWallPixels": int((restored & ~truth).sum())}}
            rows.append(row)
            with journal.open("a", encoding="utf8", newline="\n") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        model_records.append({"id": sample["id"], "cacheReused": evidence["cacheReused"], "metadata": evidence["metadata"],
                              "hawp": {key: value for key, value in evidence["hawp"].items() if key != "lines"}})
        print(json.dumps({"partition": partition, "image": sample["id"], "completed": len(model_records),
                          "total": len(samples), "profilesPerImage": len(cases)}), flush=True)
    if bindings != source_hashes():
        raise ValueError("Sources changed during evaluation; journal preserved")
    result = {"schemaVersion": 4, "partition": partition, "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "sourceSha256": bindings, "manifestSha256": sha256_file(DIRECTORY / "manifest.json"),
              "protocolSha256": sha256_file(DIRECTORY / "protocol.json"), "diagnosisSha256": sha256_file(DIRECTORY / "diagnosis.json"),
              "prototypeSelectionSha256": sha256_file(ROOT / "docs/fragment_improvement/selection.json"),
              "imageCount": len(samples), "rows": rows, "aggregate": aggregate(rows), "modelRecords": model_records,
              "scope": "Same actual source/image-bound model caches, frozen scorer and reused-test inputs. No retraining, changed neural resolution or unseen claim. Preparation and prior-v2 timing reuse are explicit."}
    if selection:
        selected = result["aggregate"][identifier("graph_guarded", selection["selected"]["profile"])]
        result["selectionSha256"] = sha256_file(DIRECTORY / "selection.json")
        result["taskGates"] = task_gates(selected, result["aggregate"]["previous_v2"], protocol)
        result["jointProgress"] = joint_progress(selected, result["aggregate"]["previous_v2"], protocol)
        result["originalDeploymentGates"] = gates(selected, result["aggregate"]["baseline"], protocol)
        result["paired"] = paired(rows)
    write(output, result)
    if partition == "development":
        select(result, output.parent / "selection.json")
    print(json.dumps({"output": str(output), "rows": len(rows), "complete": True}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("development", "holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.partition, args.output)
