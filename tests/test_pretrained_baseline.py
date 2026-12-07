"""A future trained model must not silently replace its pretrained reference."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from scripts.freeze_pretrained_baseline import SOURCE_COMMIT, build_manifest, write_or_verify

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_browser_is_the_exact_pretraining_reference():
    record = json.loads((ROOT / "docs/pretrained_baseline_v1.json").read_text(encoding="utf-8"))
    original = subprocess.check_output(["git", "-C", str(ROOT), "show", SOURCE_COMMIT + ":RoomPlanner.html"])
    snapshot = (ROOT / record["snapshot"]["path"]).read_bytes()
    assert snapshot == original
    assert hashlib.sha256(snapshot).hexdigest() == record["snapshot"]["sha256"]
    assert record == build_manifest()
    assert record["additionalTrainingPerformed"] is False
    assert record["learnedGatePresent"] is False
    assert record["usesOfficialPretrainedWeights"] is True
    assert len(record["checkpoints"]) == 2
    assert record["regression"]["imageCount"] == 20


def test_a_different_build_cannot_overwrite_the_preserved_reference(tmp_path):
    snapshot = tmp_path / "reference.html"
    write_or_verify(snapshot, b"preserved")
    write_or_verify(snapshot, b"preserved")
    with pytest.raises(FileExistsError):
        write_or_verify(snapshot, b"different future model")
    assert snapshot.read_bytes() == b"preserved"
