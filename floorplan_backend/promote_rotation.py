"""Create an application profile only when the frozen new-test guard passes."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from .evaluate import sha256_file
from .conservative_evaluation import source_hashes,validate_frozen_selection
from .recognition_service import validate_frozen_records

ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/"docs/conservative_improvement"
    selection_path=directory/"selection.json";paired_path=directory/"paired_test.json"
    validate_frozen_selection(directory,ROOT/"floorplan_backend/data/evaluation")
    bundle=validate_frozen_records(directory);selected=bundle["selection"];paired=bundle["paired"]
    if not selected["eligible"] or not paired["promotion"]["eligible"] or paired["selectionSha256"]!=sha256_file(selection_path) or paired["profile"]!=selected["profile"] or paired["sourceSha256"]!=source_hashes():
        raise ValueError("No unchanged-source candidate passed the paired new-test guard; baseline must be retained")
    profile={"method":"rotation_wall_consensus_and_door_score_adjustment","profile":selected["profile"],
        "promoted_at_utc":datetime.now(timezone.utc).isoformat(),"selectionSha256":sha256_file(selection_path),
        "pairedReportSha256":sha256_file(paired_path),"sourceSha256":source_hashes(),"checkpointSha256":paired["checkpointSha256"],
        "protocolSha256":bundle["hashes"]["protocol.json"],"manifestSha256":bundle["hashes"]["manifest.json"],
        "developmentReportSha256":bundle["hashes"]["development_grid.json"],"testPlanSha256":bundle["hashes"]["test_plan.json"],
        "scope":"Observed improvement on the fixed third unseen test20, after two rejected attempts; not guaranteed general accuracy or calibrated physical safety"}
    path=directory/"production_profile.json"
    if path.exists():raise FileExistsError("Production profile is already frozen")
    path.write_text(json.dumps(profile,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(profile["profile"]),flush=True)


if __name__=="__main__":main()
