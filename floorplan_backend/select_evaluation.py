"""Freeze an input-resolution choice using development reports only.

The decision rule is declared in the pre-inference data manifest. The holdout
runner binds this decision and both development reports by exact SHA256.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .evaluate import sha256_file


def choose_setting(baseline, candidate, rule):
    """Require useful accuracy gain, bounded safety-class loss and runtime."""
    combined = lambda report: sum(report["aggregate"][kind]["meanIoUExcludingBackground"] for kind in ("rooms", "icons")) / 2
    baseline_score, candidate_score = combined(baseline), combined(candidate)
    drops = {"wall": baseline["aggregate"]["rooms"]["classIoU"]["Wall"] - candidate["aggregate"]["rooms"]["classIoU"]["Wall"],
             "door": baseline["aggregate"]["icons"]["classIoU"]["Door"] - candidate["aggregate"]["icons"]["classIoU"]["Door"]}
    ratio = candidate["runtime"]["inferenceSeconds"]["median"] / baseline["runtime"]["inferenceSeconds"]["median"]
    conditions = {"combined_gain": candidate_score - baseline_score >= rule["minimum_combined_gain"],
                  "wall_and_door": max(drops.values()) <= rule["maximum_wall_or_door_iou_drop"],
                  "median_runtime": ratio <= rule["maximum_median_inference_time_ratio"]}
    side = rule["candidate_max_side"] if all(conditions.values()) else rule["baseline_max_side"]
    return side, {"baseline_combined_non_background_miou": baseline_score,
                  "candidate_combined_non_background_miou": candidate_score,
                  "gain": candidate_score - baseline_score, "wall_and_door_iou_drop": drops,
                  "median_inference_time_ratio": ratio, "conditions": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate)]
    expected = {s["id"] for s in manifest["samples"] if s["partition"] == "development"}
    manifest_hash = sha256_file(args.manifest)
    for report in reports:
        if report["partition"] != "development" or report["manifestSha256"] != manifest_hash or {s["id"] for s in report["samples"]} != expected:
            raise ValueError("Decision requires complete development reports for the frozen manifest")
    rule = manifest["selection"]["setting_selection_rule"]
    if [r["maxInputSide"] for r in reports] != [rule["baseline_max_side"], rule["candidate_max_side"]]:
        raise ValueError("Reports do not match the declared resolution comparison")
    selected, measured = choose_setting(*reports, rule)
    output = args.output.resolve()
    references = []
    for path in (args.baseline.resolve(), args.candidate.resolve()):
        references.append({"path": str(path.relative_to(output.parent)).replace("\\", "/"), "sha256": sha256_file(path)})
    decision = {"partition": "development", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "manifestSha256": manifest_hash, "selected_max_side": selected,
                "development_reports": references, "rule": rule, "measured_comparison": measured,
                "rationale": f"Selected {selected} using only the declared development rule. Conditions: {measured['conditions']}. Holdout scores have not been consulted.",
                "production_note": "This selects an evaluation candidate; the application default remains unchanged until a separate reviewed integration."}
    if output.exists():
        raise FileExistsError("Selection is already frozen; do not overwrite it after holdout evaluation")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
