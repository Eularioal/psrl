"""Require CPU input preparation to avoid every CUDA entry point used by vision."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

PATH = Path(__file__).resolve().parents[2] / "examples/mlgym_bench/vision.py"
SPEC = importlib.util.spec_from_file_location("vision_cpu_test", PATH)
VISION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VISION)


def test_preparation_materializes_inputs_without_cuda(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU preparation called CUDA.")

    for name in ("is_available", "init", "_lazy_init", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    (tmp_path / "config.json").write_text(json.dumps({"caption": False}))
    (tmp_path / "train_labels.json").write_text("[1, 2]")
    (tmp_path / "test_labels.json").write_text("[2]")
    np.savez(tmp_path / "images.npz", train_x=np.zeros((2, 3)), test_x=np.zeros((1, 3)))
    train = VISION.prepare_inputs("train", tmp_path, tmp_path)
    verify = VISION.prepare_inputs("verify", tmp_path, tmp_path)
    assert train["images"]["train_x"].shape == (2, 3)
    assert verify["images"]["test_x"].shape == (1, 3)
    assert verify["truth"] == [2]
