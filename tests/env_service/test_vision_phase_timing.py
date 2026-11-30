"""Verify phase attribution and execute the vision pipeline with CPU tensors."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "docs/env-worker-deep-dive/env-service-verification/scripts/partition_vision_worker.py"
spec = importlib.util.spec_from_file_location("vision_timing", SCRIPT)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_pending_device_work_is_charged_to_previous_phase():
    now = [0.0]
    emitted = []
    trace = worker.PhaseTrace(clock=lambda: now[0], emit=emitted.append)
    trace.phase("train_compute")
    now[0] = 2
    trace.synchronize = lambda: now.__setitem__(0, now[0] + 3)
    trace.phase("checkpoint_save")
    assert trace.rows[0]["elapsed_s"] == 5
    assert trace.current["started_s"] == 5
    assert emitted[0]["status"] == "started"


def test_failed_synchronization_keeps_original_phase():
    trace = worker.PhaseTrace(emit=lambda row: None)
    trace.phase("train_compute")

    def fail():
        raise RuntimeError("Injected device failure.")

    trace.synchronize = fail
    with pytest.raises(RuntimeError):
        try:
            trace.phase("checkpoint_save")
        except RuntimeError as error:
            trace.finish("failed", error)
            raise
    assert trace.rows[-1]["phase"] == "train_compute"
    assert trace.rows[-1]["status"] == "failed"


def test_main_preserves_error_and_emits_failure(monkeypatch, capsys):
    def fail(trace):
        trace.phase("data_read")
        raise FileNotFoundError("Missing input.")

    monkeypatch.setattr(worker, "run", fail)
    with pytest.raises(FileNotFoundError):
        worker.main()
    events = [json.loads(line.split("=", 1)[1]) for line in capsys.readouterr().err.splitlines()]
    assert events[-1]["phase"] == "data_read"
    assert events[-1]["error_type"] == "FileNotFoundError"
    assert events[-1]["status"] == "failed"


def test_real_vision_train_and_verify_on_cpu(tmp_path, monkeypatch, capsys):
    import numpy as np
    import torch
    import torch._dynamo  # noqa: F401

    # Execute real model and checkpoint code, substituting CPU devices only.
    tensor, arange, load = torch.tensor, torch.arange, torch.load
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "arange", lambda *a, **kw: arange(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: load(*a, **{**kw, "map_location": "cpu"}))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda model: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    public, private = tmp_path / "public", tmp_path / "private"
    public.mkdir()
    private.mkdir()
    (public / "config.json").write_text('{"caption": false}')
    (public / "train_labels.json").write_text("[0, 1]")
    (private / "test_labels.json").write_text("[0, 1]")
    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    np.savez(public / "images.npz", train_x=images, test_x=images)
    source = (ROOT / "examples/mlgym_bench/vision.py").read_text()
    source = source.replace("*, epochs=2, training_hook=None", "*, epochs=2, training_hook=None, learning_rate=3e-3")
    source = source.replace("lr=3e-3)", "lr=learning_rate)")
    runtime = tmp_path / "vision.py"
    runtime.write_text(source)
    original_spec = importlib.util.spec_from_file_location
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(util=SimpleNamespace(
        spec_from_file_location=lambda name, path: original_spec(name, runtime),
        module_from_spec=importlib.util.module_from_spec,
    )))
    monkeypatch.setattr(worker, "Path",
                        lambda path: tmp_path / "model.pt" if path == "/artifact/model.pt" else Path(path))
    for mode in ("train", "verify"):
        monkeypatch.setattr(sys, "argv", ["worker", "--mode", mode, "--steps", "1", "--learning-rate", "0.003",
                                         "--data-root", str(public)])
        worker.main()
        captured = capsys.readouterr()
        result = json.loads(next(line.split("=", 1)[1] for line in captured.out.splitlines()
                                 if line.startswith("PARTITION_RESULT=")))
        assert result["timing_schema"] == 2
        stages = {row["phase"]: row for row in result["phases"]}
        assert stages["torch_import"]["status"] == "complete"
        assert stages["data_read"]["finished_s"] <= stages["model_setup"]["started_s"]
        assert result["compute_s"] == stages[f"{mode}_compute"]["elapsed_s"]
        assert result["preparation_s"] == stages[f"{mode}_compute"]["started_s"]
        assert 0 <= result["compute_s"] <= result["task_wall_s"]
        if mode == "train":
            assert result["updates"] == 1
            assert stages["checkpoint_save"]["started_s"] >= stages["train_compute"]["finished_s"]
        else:
            assert 0 <= result["accuracy"] <= 1
