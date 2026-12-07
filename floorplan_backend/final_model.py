"""Frozen final project ensemble, selected with an explicit accuracy trade-off.

This entry point selects the evaluated graph-guarded output for the final
application and its embedded samples. Historical experimental gates remain
unchanged. Official checkpoints are never downloaded here.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = Path(__file__).with_name("final_profile.json")
MODEL_ID = "room-planner-structural-final-v1"


def load_final_profile():
    """Reject a changed selection, decoder or checkpoint identity before use."""
    from .fragment_service import DIRECTORY, fragment_policy
    from .evaluate import sha256_file
    from .download_assets import WEIGHTS_SHA256
    from .hawp_model import WEIGHTS_SHA256 as HAWP_SHA256

    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    selection, decision = fragment_policy()
    if (profile["modelId"] != MODEL_ID or profile["schemaVersion"] != 1
            or profile["geometryMethod"] != "graph_guarded"
            or profile["selectionPolicy"] != "accepted_centerline_junction_tradeoff"
            or profile["maxSide"] != 768
            or profile["decoderProfile"] != selection["selected"]["profile"]
            or profile["semanticProfile"] != {"max_side": 768, "wall_alpha": 1.0, "door_bias": 0.5}):
        raise ValueError("The final project profile differs from its frozen configuration")
    for name in ("selection.json", "decision.json"):
        if profile["evidenceSha256"][name] != sha256_file(DIRECTORY / name):
            raise ValueError("The final project evidence changed: " + name)
    expected = {
        "floorplan_backend/weights/model_best_val_loss_var.pkl": (208651193, WEIGHTS_SHA256),
        "floorplan_backend/weights/hawpv3-imagenet-03a84.pth": (47315279, HAWP_SHA256),
    }
    actual = {item["path"]: (item["bytes"], item["sha256"]) for item in profile["checkpoints"]}
    if len(profile["checkpoints"]) != 2 or actual != expected:
        raise ValueError("The final project checkpoint identities changed")
    return profile, decision


def verify_assets():
    """Check both local official weights without fetching or loading a model."""
    profile, decision = load_final_profile()
    assets = []
    for item in profile["checkpoints"]:
        path = ROOT / item["path"]
        if not path.is_file():
            raise FileNotFoundError("Missing local checkpoint: " + item["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != item["bytes"] or digest != item["sha256"]:
            raise ValueError("Changed local checkpoint: " + item["path"])
        assets.append({"path": item["path"], "bytes": item["bytes"], "sha256": digest})
    return {"modelId": MODEL_ID, "verified": True, "checkpoints": assets,
            "originalDeploymentGatesPassed": decision["eligible"],
            "selectionPolicy": profile["selectionPolicy"], "networkDownloads": 0}


def analyze_final(image_path, *, max_side=768, device="cpu", sample_id="final-upload", image_url=None):
    """Run the two unchanged networks and export the final selected wall mask.

    All non-Wall obstacles remain the established semantic predictions. The
    reference wall geometry and failed historical gate status travel with the
    result, so a final selection cannot be mistaken for universal improvement.
    """
    from PIL import Image, ImageOps
    from .structure_evidence import acquire_evidence
    from .fragment_decoder import prepare_fragments
    from .evaluate_centerline import decode
    from .fragment_service import export_fragment
    from .inference import model_metadata

    if max_side != 768:
        raise ValueError("The frozen final model requires max_side=768")
    profile, decision = load_final_profile()
    started = time.perf_counter()
    evidence = acquire_evidence(image_path, device=device)
    if evidence["metadata"]["semanticProfile"] != profile["semanticProfile"]:
        raise ValueError("The active semantic profile differs from the final project selection")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    prepared = prepare_fragments(evidence, image)
    decoded = decode(evidence, image, "graph_guarded", profile["decoderProfile"], prepared)
    candidate = export_fragment(evidence, decoded)

    # Only the wall geometry changes; keep the original room/opening/fixture data.
    baseline = evidence["baselinePlan"]
    sample = deepcopy(baseline)
    sample.update({"id": sample_id, "image": image_url,
                   "walls": candidate["walls"], "structure": candidate["structure"],
                   "geometrySource": "Final-v1 graph-guarded ensemble; explicit project trade-off selection",
                   "note": "Final project selection, not a passed historical promotion gate. Review boundaries, measured scale and Door operation before placement."})
    sample.pop("geometryCleanup", None)
    sample["structure"].update({"selectedForFinalArtifact": True,
                                "geometryPromoted": decision.get("promotedMethod") == "graph_guarded"})
    sample["finalModelSelection"] = {"modelId": MODEL_ID, "geometryMethod": "graph_guarded",
                                    "selectionPolicy": profile["selectionPolicy"],
                                    "originalDeploymentGatesPassed": decision["eligible"]}
    model = model_metadata()
    model.update({"name": "CubiCasa5K + HAWPv3 + graph-guarded wall decoder",
                  "finalModelId": MODEL_ID, "finalProfile": deepcopy(profile),
                  "selectionPolicy": profile["selectionPolicy"],
                  "originalDeploymentGatesPassed": decision["eligible"],
                  "structureGeometryPromoted": decision.get("promotedMethod") == "graph_guarded",
                  "fragmentTaskTargetMet": decision["taskTargetMet"],
                  "fragmentJointProgress": decision["jointProgress"],
                  "newTrainingPerformed": False, "networkDownloads": 0})
    return {"model": model, "sample": sample,
            "reference": {"method": "established_semantic", "walls": deepcopy(baseline["walls"]),
                          "geometrySource": baseline.get("geometrySource", "Established four-view semantic prediction")},
            "execution": {"device": device, "seconds": time.perf_counter() - started,
                          "imageSha256": evidence["metadata"]["imageSha256"],
                          "neuralOutputCacheUsed": False,
                          "sharedCubiCasaForwardCount": evidence["metadata"]["sharedForwardCount"],
                          "additionalJunctionForwardCount": evidence["metadata"]["additionalCubiCasaForwards"]}}


def main():
    """Write an actual final prediction or verify the prepared local bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local weights and the frozen profile")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, help="Write the model/sample/reference JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.check and (args.image or args.output):
        parser.error("Use --check separately from --image/--output")
    if not args.check and (args.image is None or args.output is None):
        parser.error("Specify --image and --output, or use --check")
    try:
        if args.check:
            print(json.dumps(verify_assets(), indent=2))
            return
        result = analyze_final(args.image, device=args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"modelId": MODEL_ID, "output": str(args.output),
                          "walls": len(result["sample"]["walls"]),
                          "originalDeploymentGatesPassed": result["model"]["originalDeploymentGatesPassed"],
                          "seconds": round(result["execution"]["seconds"], 3)}, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
