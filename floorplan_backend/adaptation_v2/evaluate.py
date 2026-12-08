"""One frozen selection, identical evidence, native SVG truth for every arm."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import time
import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT, WORK, read, write, sha
from ..gate_learning.cache import to_device, apply_prediction, final_decode, unpack_evidence
from ..gate_learning.learned import load as load_v1
from ..gate_learning.train import summarize
from .source_data import STUDY
from .features import ensure, targets
from .artifacts import load, freeze_selection, ARTIFACTS
from .diagnose import measure, CACHE as DIAGNOSTIC_CACHE

OUTPUT = WORK / "cache/adaptation_evaluation"


def paired(rows, first, second, key):
    values = np.asarray([r["arms"][first]["metrics"][key] - r["arms"][second]["metrics"][key] for r in rows], dtype=float)
    rng = np.random.default_rng(2039)
    draws = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1)
    return {"macroDifference": float(values.mean()), "wins": int((values > 1e-9).sum()),
            "ties": int((np.abs(values) <= 1e-9).sum()), "losses": int((values < -1e-9).sum()),
            "pairedBootstrap95Percentile": np.quantile(draws, [.025, .975]).tolist(),
            "scope": "Descriptive paired resampling, one small fixed cohort, not a population guarantee."}


def run(device="cuda"):
    selection = freeze_selection()
    if not (ARTIFACTS / "manifest.json").exists():
        raise ValueError("Export and freeze portable weights before test inference")
    artifacts_sha = sha(ARTIFACTS / "manifest.json")
    models = {"v1_joint": load_v1("joint", device),
              "data_aligned": load("data_aligned", device), "anchored": load("anchored", device)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    groups = {}
    demos = read(ROOT / "dist/data/floorplans.json")["samples"]
    fresh = [s for s in read(STUDY / "manifest.json")["samples"] if s["partition"] == "test"]
    for name, samples in (("diagnostic3", demos), ("freshTest20", fresh)):
        rows = []
        for sample in samples:
            if name == "diagnostic3":
                path = ROOT / "dist" / sample["image"]
                cached = torch.load(DIAGNOSTIC_CACHE / (sample["id"] + ".pt"), map_location="cpu", weights_only=True)
                if cached["diagnosticImageSha256"] != sha(path):
                    raise ValueError("Changed diagnostic image")
                truth_path = ROOT / "dist/data/floorplan" / (sample["id"] + "_gt_rooms.png")
                icons_path = ROOT / "dist/data/floorplan" / (sample["id"] + "_gt_icons.png")
                rooms, icons = np.asarray(Image.open(truth_path)), np.asarray(Image.open(icons_path))
                label_binding = {"roomsSha256": sha(truth_path), "iconsSha256": sha(icons_path)}
            else:
                path = WORK / sample["image"]
                cached = ensure(sample, device)
                _, (rooms, icons) = targets(sample, cached, "cpu", allow_test=True)
                label_binding = {"labelsSha256": sample["labelsSha256"], "svgSha256": sample["svgSha256"]}
            reference = unpack_evidence(cached["evidence"])
            batch = to_device(cached, device)
            image = Image.open(path).convert("RGB")
            baseline = unpack_evidence(cached["baselineDecoded"])
            actual = rooms == 2
            before = baseline["room_mask"] == 2
            arms = {}
            for arm in ("pretrained", *models):
                started = time.perf_counter()
                if arm == "pretrained":
                    decoded = baseline
                else:
                    with torch.no_grad():
                        prediction = models[arm](batch)
                    decoded = final_decode(apply_prediction(cached, prediction), image)
                metrics = measure(decoded["room_mask"], decoded["icon_mask"], rooms, icons, reference)
                after = decoded["room_mask"] == 2
                edits = {"removedTrueWall": int((before & ~after & actual).sum()),
                         "removedFalseWall": int((before & ~after & ~actual).sum()),
                         "addedTrueWall": int((~before & after & actual).sum()),
                         "addedFalseWall": int((~before & after & ~actual).sum())}
                arms[arm] = {"metrics": metrics, "editsVsPretrained": edits,
                             "headAndDecodeSeconds": time.perf_counter() - started}
                np.savez_compressed(OUTPUT / (sample["id"] + "_" + arm + ".npz"),
                                    room_mask=decoded["room_mask"], icon_mask=decoded["icon_mask"])
            row = {"id": sample["id"], "official_folder": sample.get("official_folder", sample.get("provenance", {}).get("officialFolder")),
                   "imageSha256": sha(path), "imageSize": list(image.size), "workSize": list(cached["workSize"]),
                   "groundTruthBinding": label_binding, "arms": arms}
            rows.append(row)
            print({"group": name, "id": sample["id"],
                   "wallIoU": {k: round(v["metrics"]["wallIoU"], 6) for k, v in arms.items()}}, flush=True)
        aggregates = {arm: summarize([{"metrics": row["arms"][arm]["metrics"]} for row in rows]) for arm in ("pretrained", *models)}
        differences = {arm + "_vs_" + reference: paired(rows, arm, reference, "wallIoU")
                       for arm, reference in ((selection["selectedArm"], "pretrained"),
                                              (selection["selectedArm"], "v1_joint"),
                                              ("anchored", "data_aligned"))}
        groups[name] = {"scope": "Already observed diagnostic/development scans; never an unseen test." if name == "diagnostic3" else
                        "20 new official test identities, excluded from all v1/v2 optimization and selection.",
                        "aggregate": aggregates, "pairedWallIoU": differences, "rows": rows}
        write(STUDY / (name + ".json"), groups[name])
    report = {"schemaVersion": 2, "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "device": device, "selectionSha256": sha(STUDY / "selection.json"),
              "artifactManifestSha256": artifacts_sha, "selectedArm": selection["selectedArm"],
              "protocolSha256": sha(STUDY / "protocol.json"), "manifestSha256": sha(STUDY / "manifest.json"),
              "v1ArtifactsPreservedSha256": sha(ROOT / "assets/gate_pilot/manifest.json"),
              "allArmsUseSamePixelsAndDecoder": True, "modelSelectionUsesFreshTest": False,
              "timingScope": "Cached common frozen backbone evidence. Head/decode timing is diagnostic; no end-to-end speed claim.",
              "groups": groups}
    write(STUDY / "results.json", report)
    print({"selectedArm": report["selectedArm"], "aggregates": {k: v["aggregate"] for k, v in groups.items()}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args().device)
