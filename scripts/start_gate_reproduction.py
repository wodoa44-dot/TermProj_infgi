"""Archive recorded pilot outputs before a deliberate reproduction in a fresh clone.

Frozen inputs and all previous outputs are preserved. This changes the clone's
tracked reports, so use a separate checkout for reproduction, not a submission copy.
"""
import argparse
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.data import WORK, STUDY, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.run_id):
        parser.error("Use a short alphanumeric run identifier")
    directory = WORK / "runs" / args.run_id
    if directory.exists():
        raise ValueError("Choose an unused run identifier")
    destination = directory / "reference_records"
    destination.mkdir(parents=True)
    files = [STUDY / name for name in ("selection.json", "test_results.json", "gate_training.json",
                                       "joint_training.json", "gradient_verification.json", "portable_verification.json")]
    files += [ROOT / "assets/gate_pilot" / name for name in ("gate.npz", "joint.npz", "manifest.json")]
    moved = []
    for source in files:
        if not source.exists():
            continue
        target = destination / source.relative_to(ROOT)
        if not source.resolve().is_relative_to(WORK.resolve()) or not target.resolve().is_relative_to(WORK.resolve()):
            raise ValueError("Archive path escaped the workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        moved.append(source.relative_to(ROOT).as_posix())
    write(directory / "reproduction.json", {"runId": args.run_id, "archived": moved,
                                            "unchangedInputs": ["manifest.json", "selection_plan.json", "protocol.json"]})
    print("Archived reference records below", destination)
    print("Continue with the same run identifier:", args.run_id)


if __name__ == "__main__":
    main()
