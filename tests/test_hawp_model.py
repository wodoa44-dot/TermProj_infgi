"""Actual pretrained HAWP loading and source-port invariants; no downloads."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from floorplan_backend.hawp_model import WEIGHTS_PATH, WEIGHTS_SHA256, load_hawp, predict_lines

ROOT = Path(__file__).resolve().parents[1]


def test_actual_checkpoint_loads_strictly_and_emits_finite_original_image_lines():
    path = ROOT / "dist/data/floorplan/cubicasa_01.png"
    if not WEIGHTS_PATH.is_file() or not path.is_file():
        pytest.skip("Prepare the official optional HAWPv3 checkpoint to run real model integration")
    assert hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest() == WEIGHTS_SHA256
    torch.set_num_threads(4)
    with Image.open(path) as image:
        width, height = image.size
        result = predict_lines(image)
    assert result["parameterCount"] == 11730496
    assert result["inputShape"] == [1, 1, 512, 512]
    assert result["lines"]
    for line in result["lines"]:
        points = np.asarray(line["points"])
        assert points.shape == (2, 2) and np.isfinite(points).all()
        assert np.all((points[:, 0] >= 0) & (points[:, 0] <= width))
        assert np.all((points[:, 1] >= 0) & (points[:, 1] <= height))
        assert 0.05 <= line["score"] <= 1
    assert not any("encoder" in key for key in load_hawp().state_dict())


def test_checkpoint_model_refuses_training_instead_of_calling_omitted_cuda_encoder():
    if not WEIGHTS_PATH.is_file():
        pytest.skip("Optional real model is not prepared")
    model = load_hawp()
    try:
        model.train()
        with pytest.raises(RuntimeError, match="inference only"):
            model(torch.zeros((1, 1, 32, 32)))
    finally:
        model.eval()
