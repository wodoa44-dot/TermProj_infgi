"""Known-geometry and frozen-input checks for the paired arrangement study.

These checks neither execute an optimizer nor use its scoring/grid functions.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from arrangement_oracle import Oracle, distinct

DIRECTORY=ROOT/"docs/arrangement_improvement"


def data():return json.loads((DIRECTORY/"cases.json").read_text())["cases"]


def test_frozen_input_counts_hashes_and_source_snapshot():
    protocol=json.loads((DIRECTORY/"protocol.json").read_text())
    assert hashlib.sha256((DIRECTORY/"cases.json").read_bytes()).hexdigest()==protocol["casesSha256"]
    assert protocol["seeds"]==[2039,2040,2041] and protocol["restarts"]==24 and protocol["maxCandidateTrials"]==20
    assert protocol["timeoutMs"]==15000
    cases=data()
    assert len(cases)==18 and sum(c["partition"]=="development" for c in cases)==8
    assert sum(c["partition"]=="holdout" for c in cases)==10
    assert len({c["id"] for c in cases})==18 and all(4<=len(c["furniture"])<=8 for c in cases)
    for relative,expected in protocol["sourceSha256"].items():
        assert hashlib.sha256((ROOT/relative).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected
    baseline=protocol["baseline"]
    assert hashlib.sha256((ROOT/baseline["baselineSource"]).read_bytes()).hexdigest()==baseline["baselineSourceSha256"]
    assert hashlib.sha256((ROOT/baseline["planManifest"]).read_bytes()).hexdigest()==baseline["planManifestSha256"]


def test_geometry_oracle_rejects_outside_hole_unknown_room_and_changed_lock():
    cases={c["id"]:c for c in data()}
    case=cases["dev-wide-crossing"];oracle=Oracle(case)
    item={**case["furniture"][0],"x":220,"y":120}
    assert oracle.physical_errors([item])==[]
    assert oracle.physical_errors([{**item,"x":30}])
    invalid=copy.deepcopy(case);invalid["furniture"][0]["roomId"]="does-not-exist"
    assert any("requested room does not exist" in e for e in Oracle(invalid).physical_errors([item]))
    hole=cases["dev-hole"]
    assert Oracle(hole).physical_errors([{**hole["furniture"][0],"x":330,"y":280}])
    fixed=cases["dev-locked"];locked=next(i for i in fixed["furniture"] if i["locked"])
    assert Oracle(fixed).physical_errors([locked])==[]
    assert any("locked pose changed" in e for e in Oracle(fixed).physical_errors([{**locked,"x":locked["x"]+.01}]))


def test_identical_copy_swaps_and_square_rotation_do_not_add_alternatives():
    case=next(c for c in data() if c["id"]=="dev-wide-crossing")
    requests={i["id"]:i for i in case["furniture"]}
    chairs=[i for i in case["furniture"] if i["type"]=="chair"]
    left=[{**chairs[0],"x":120,"y":120},{**chairs[1],"x":220,"y":120}]
    swapped=[{**left[0],"x":220},{**left[1],"x":120}]
    assert not distinct(left,swapped,requests,100)
    assert not distinct([left[0]],[{**left[0],"rotation":90}],requests,100)
    desk=next(i for i in case["furniture"] if i["type"]=="desk")
    assert distinct([{**desk,"x":220,"y":120}],[{**desk,"x":220,"y":120,"rotation":90}],requests,100)


def test_static_disconnections_are_reported_and_not_used_as_door_tasks():
    case=next(c for c in data() if c["id"]=="test-disconnected")
    reference=case["reference"]
    assert len([s for s in reference["originalComponentSizes"] if s>=3])==2
    assert reference["excludedDoorPairs"]["differentOriginalComponents"]>0
    assert not reference["doorPairs"]
    assert all(r["referenceIds"] for r in reference["serviceRequests"])
