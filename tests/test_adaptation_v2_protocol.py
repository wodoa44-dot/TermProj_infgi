"""Scientific safeguards for the native-data repair experiment."""
import io
import json
from pathlib import Path

import numpy as np
import pytest

from floorplan_backend.adaptation_v2.source_data import VerifiedRangeReader, STUDY
from floorplan_backend.gate_learning.data import ROOT, read


def test_cohort_uses_same_development_ids_and_new_official_test_ids():
    plan = read(STUDY / "selection_plan.json")
    old = read(ROOT / "docs/gate_learning/manifest.json")["samples"]
    rows = plan["samples"]
    official = read(ROOT / "docs/model_evaluation/official_splits.json")["splits"]
    for partition in ("train", "validation"):
        assert {r["id"] for r in rows if r["partition"] == partition} == {
            r["id"] for r in old if r["partition"] == partition}
    fresh = {r["official_folder"].split("/")[-1] for r in rows if r["partition"] == "test"}
    assert len(fresh) == 20
    assert not fresh.intersection(plan["excludedTestNumericIds"])
    assert not fresh.intersection(r["official_folder"].split("/")[-1] for r in old)
    assert len({r["official_folder"] for r in rows}) == 100
    for row in rows:
        assert row["official_folder"] in {s.strip("/") for s in official[row["officialSplit"]]["folders"]}


class FakeResponse:
    def __init__(self, status, header, payload=b"abc"):
        self.status_code, self.headers, self.payload = status, {"Content-Range": header}, payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_bytes(self):
        yield self.payload


class FakeClient:
    def __init__(self, response):
        self.response = response

    def stream(self, *args, **kwargs):
        return self.response


@pytest.mark.parametrize("status,header", [(200, None), (206, "bytes 4-6/10"), (206, "bytes 0-2/11")])
def test_range_reader_rejects_ignored_or_wrong_ranges(monkeypatch, status, header):
    monkeypatch.setattr("floorplan_backend.adaptation_v2.source_data.time.sleep", lambda _: None)
    reader = VerifiedRangeReader(FakeClient(FakeResponse(status, header)), size=10)
    with pytest.raises(ValueError, match="range mismatch"):
        reader.read(3)
    assert reader.tell() == 0


def test_range_reader_checks_length_and_zip64_style_end_seek(monkeypatch):
    monkeypatch.setattr("floorplan_backend.adaptation_v2.source_data.time.sleep", lambda _: None)
    reader = VerifiedRangeReader(FakeClient(FakeResponse(206, "bytes 7-9/10")), size=10)
    reader.seek(-3, 2)
    assert reader.read(3) == b"abc"
    assert reader.tell() == 10
    assert reader.read(1) == b""
    reader = VerifiedRangeReader(FakeClient(FakeResponse(206, "bytes 0-3/10")), size=10)
    with pytest.raises(ValueError, match="Truncated"):
        reader.read(4)


def test_test_labels_are_blocked_before_file_access():
    pytest.importorskip("torch")
    from floorplan_backend.adaptation_v2.features import targets
    with pytest.raises(ValueError, match="Held-out"):
        targets({"partition": "test"}, {})


def test_anchor_protects_correct_pixels_and_allows_corrections():
    torch = pytest.importorskip("torch")
    from floorplan_backend.adaptation_v2.train import anchor_loss
    base = torch.tensor([[[[3., -3., 3., -3.]]]])
    delta = torch.tensor([[[[1., 1., 4., 4.]]]], requires_grad=True)
    junction = torch.zeros(1, 13, 1, 4)
    prediction = {"wallLogits": base + delta, "junctionLogits": junction}
    truth = {"wall": torch.tensor([[[[1., 0., 0., 1.]]]])}
    batch = {"baseWallMargin": base, "baseJunctionLogits": junction}
    wall, point = anchor_loss(prediction, truth, batch)
    assert float(wall) == 1.
    wall.backward()
    assert torch.equal(delta.grad, torch.tensor([[[[1., 1., 0., 0.]]]]))
    assert float(point) == 0.


def test_frozen_protocol_does_not_select_on_demos_or_test():
    protocol = read(STUDY / "protocol.json")
    assert protocol["seed"] == 2039
    assert protocol["freshTestCount"] == 20
    assert protocol["training"]["gate"]["epochs"] == 12
    assert protocol["training"]["joint"]["epochs"] == 8
    assert "Never select on the 3 diagnostic demos or fresh test20" in protocol["training"]["checkpointSelection"]
