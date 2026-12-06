"""Acceptance-policy checks for resolution selection before holdout exposure."""
from copy import deepcopy

import pytest

from floorplan_backend.prepare_evaluation import SETTING_SELECTION_RULE
from floorplan_backend.select_evaluation import choose_setting


def report(room=.6, icon=.5, wall=.8, door=.6, seconds=1):
    return {"aggregate": {"rooms": {"meanIoUExcludingBackground": room, "classIoU": {"Wall": wall}},
                          "icons": {"meanIoUExcludingBackground": icon, "classIoU": {"Door": door}}},
            "runtime": {"inferenceSeconds": {"median": seconds}}}


def test_resolution_candidate_requires_all_predeclared_conditions():
    baseline = report()
    candidate = report(room=.64, icon=.54, wall=.82, door=.65, seconds=1.5)
    chosen, evidence = choose_setting(baseline, candidate, SETTING_SELECTION_RULE)
    assert chosen == 1024
    assert evidence["gain"] == pytest.approx(.04)
    assert all(evidence["conditions"].values())


@pytest.mark.parametrize("change", ["negligible_gain", "wall_regression", "door_regression", "excessive_latency"])
def test_resolution_retains_baseline_when_one_condition_fails(change):
    candidate = deepcopy(report(room=.64, icon=.54, wall=.82, door=.65, seconds=1.5))
    if change == "negligible_gain":
        candidate["aggregate"]["rooms"]["meanIoUExcludingBackground"] = .601
        candidate["aggregate"]["icons"]["meanIoUExcludingBackground"] = .501
    elif change == "wall_regression":
        candidate["aggregate"]["rooms"]["classIoU"]["Wall"] = .78
    elif change == "door_regression":
        candidate["aggregate"]["icons"]["classIoU"]["Door"] = .58
    else:
        candidate["runtime"]["inferenceSeconds"]["median"] = 2.1
    chosen, evidence = choose_setting(report(), candidate, SETTING_SELECTION_RULE)
    assert chosen == 768
    assert not all(evidence["conditions"].values())
