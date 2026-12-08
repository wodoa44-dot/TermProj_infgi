"""Check the committed weight archives and binding to real selected training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("arm",["cnn_only","hawp_only","fusion"])
def test_portable_archive_matches_selected_real_training(arm):
    selection=json.loads((ROOT/"docs/single_model_ablation/selection.json").read_text())
    record=selection["arms"][arm]
    path=ROOT/record["portablePath"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record["portableSha256"]
    assert record["stateMaxAbsoluteReconstructionError"]<=1e-6
    with np.load(path,allow_pickle=False) as values:
        assert len(values.files)>0
        if arm=="cnn_only":
            assert all(key.startswith("offset::cubi_") for key in values.files)
            assert record["parameterCounts"]=={"cubi":42328,"hawp":0,"gate":0}
        elif arm=="hawp_only":
            assert all(key.startswith("offset::hawp_") for key in values.files)
            assert record["parameterCounts"]=={"cubi":0,"hawp":775332,"gate":0}
        else:
            assert any(key.startswith("replace::fusion.") for key in values.files)
        assert all(np.isfinite(values[key]).all() for key in values.files)
    training=json.loads((ROOT/("docs/single_model_ablation/"+arm+"_training.json")).read_text())
    assert training["finishedAtUtc"] and not training["testImagesLoaded"] and not training["testLabelsUsed"]
    native=[row for row in training["epochs"] if row["stage"]!="gate"]
    assert len(native)==8
    assert record["selected"]["stage"] in ["native","joint"]
    for group,count in record["parameterCounts"].items():
        if count:
            assert record["parameterDelta"][group]>0


def test_unsupported_wall_metric_is_not_fabricated():
    report=json.loads((ROOT/"docs/single_model_ablation/results.json").read_text())
    sparse=json.loads((ROOT/"docs/single_model_ablation/sparse_results.json").read_text())
    for source in [report,sparse]:
        for group in source["groups"].values():
            for arm,values in group["aggregate"].items():
                if arm.startswith("hawp_"):assert values["wallIoU"] is None
            for row in group["rows"]:
                for arm,values in row["arms"].items():
                    if arm.startswith("hawp_"):
                        assert values["wallIoU"] is None
                        assert values["wallIntersection"] is None
                        assert values["wallUnion"] is None


@pytest.mark.parametrize("arm",["cnn_only","hawp_only","fusion"])
def test_lossless_offsets_preserve_selected_checkpoint_identity(arm):
    manifest=json.loads((ROOT/"assets/single_model_ablation/lossless_manifest.json").read_text())
    selection=json.loads((ROOT/"docs/single_model_ablation/selection.json").read_text())
    record=manifest["arms"][arm]
    assert record["stateBitwiseExact"] and record["stateMaxAbsoluteError"]==0
    assert record["checkpointSha256"]==selection["arms"][arm]["checkpointSha256"]
    path=ROOT/record["portablePath"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record["portableSha256"]
    with np.load(path,allow_pickle=False) as archive:
        assert any(key.startswith("offset::") for key in archive.files)
        assert all(archive[key].dtype==np.float64 for key in archive.files if key.startswith("offset::"))
