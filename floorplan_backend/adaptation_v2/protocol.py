"""Freeze the v2 protocol before native-target optimization or test inference."""
import json
from ..gate_learning.data import ROOT, read, write, sha
from .source_data import STUDY, source_plan


def freeze():
    path = STUDY / "protocol.json"
    if path.exists():
        return read(path)
    source_plan()
    original = read(ROOT / "docs/gate_learning/protocol.json")
    value = {
        "schemaVersion": 2, "seed": 2039, "frozenBeforeOptimization": True,
        "selectionPlanSha256": sha(STUDY / "selection_plan.json"),
        "developmentCounts": {"train": 64, "validation": 16}, "freshTestCount": 20,
        "arms": {
            "pretrained": "Official pretrained CNN and HAWP, no additional training, unchanged final decoder.",
            "v1_joint": "Preserved committed SKv4 pilot joint model; no v2 selection.",
            "data_aligned": "Reset official heads and zero Gate residuals; original native scans, SVG semantic masks and junctions.",
            "anchored": "Same native data, initialization, order and updates as data_aligned, plus correct-pixel wall and junction drift regularization."
        },
        "preprocessing": original["preprocessing"],
        "training": {**original["training"],
            "loss": "Preserved v1 supervised_loss and weights; original Wall2 mask and original typed junctions. HAWP 128-grid line targets are skeletons of area-resized original Wall2/Railing8 occupancy >0.05, avoiding loss of one-pixel full-resolution lines during downsampling.",
            "checkpointSelection": "Evaluate every epoch on the same 16 native validation plans. Score = 0.40 Wall IoU +0.35 centerline F1 +0.25 junction F1 -2*max(0, baseline macro Wall IoU -candidate macro Wall IoU). Select best gate for joint initialization, best gate/joint per arm, then best arm. Earliest wins exact ties. Never select on the 3 diagnostic demos or fresh test20."
        },
        "anchor": {"wallCoefficient": .05, "junctionCoefficient": .005,
            "wall": "Mean squared final-minus-anchor wall logit delta only where the baseline sign agrees with the TRAIN label and abs(base margin)>1. Genuine training errors are not anchored.",
            "junction": "Mean squared final-minus-anchor typed junction logit delta over the full work grid."},
        "frozen": original["frozen"],
        "evaluation": {
            "common": "Identical native PNG pixels, cached neural evidence, official masks, work max_side768/no upscaling, four CNN rotations, HAWP512, graph decoder and metric implementation for all arms.",
            "developmentDemos": "1191,2536,2530 already observed; diagnostic/regression results only.",
            "heldOut": "New 20 official test identities selected before labels/inference; all previously recorded IDs and all old v1 cohort IDs excluded.",
            "testRelease": "Write selection.json with checkpoint SHA256s before any fresh test model evaluation.",
            "metrics": "Macro and pooled exact Wall2 IoU; structure2+8 centerline and junction F1 at 0.005/0.01/0.02 diagonal tolerance; main0.01; door/window invariance and new wall inside predicted openings.",
            "uncertainty": "Paired descriptive bootstrap interval, seed2039,2000 draws; one small cohort and one training seed."
        },
        "promotion": "Only promote the learned planner if the selected validation result retains macro Wall IoU and all protected masks; report fresh-test and all3demo regressions even if they prevent promotion.",
        "interpretationLimits": [
            "Data alignment changes raster domain/resolution and label convention together; this experiment does not separate those factors.",
            "Native HAWP line-target rasterization is also corrected for its output grid.",
            "The anchor ablation isolates the declared preservation penalty on the same native cohort.",
            "Official pretrained backbones already saw the official training partition; no additional training means no additional project adaptation.",
            "64-image, single-seed adaptation is a pilot, not full dataset training or a population guarantee.",
            "The mirror's PNG bytes sometimes differ; mismatches are rejected and official archive PNGs used, without selecting by model performance."
        ]
    }
    write(path, value)
    return value


if __name__ == "__main__":
    freeze()
    print(json.dumps({"protocolSha256": sha(STUDY / "protocol.json")}))
