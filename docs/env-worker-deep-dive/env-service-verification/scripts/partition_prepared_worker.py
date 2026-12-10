"""Prepare immutable Science inputs on CPU, then run CUDA after explicit activation."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def prepare(payload):
    sys.path.insert(0, "/study")
    from partition_worker import PhaseTrace, report_result

    trace = PhaseTrace()
    trace.phase("torch_import")
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation began with an initialized CUDA context.")
    spec = importlib.util.spec_from_file_location("vision", "/study/examples/mlgym_bench/vision.py")
    vision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vision)
    args = SimpleNamespace(mode=payload["mode"], steps=payload["epochs"],
                           learning_rate=payload["learning_rate"], checkpoint=Path(payload["checkpoint"]))
    task_root = Path(payload["task_root"])
    inputs = vision.prepare_inputs(args.mode, task_root / "public", task_root / "private", phase_hook=trace.phase)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation initialized CUDA before GPU admission.")
    trace.phase("gpu_admission_wait")

    def execute():
        trace.phase("cuda_probe")
        readback = (torch.arange(32, device="cuda") + 1).sum().item()
        trace.synchronize = torch.cuda.synchronize
        result = vision.evaluate(args.mode, task_root / "public", args.checkpoint, task_root / "private",
                                 epochs=args.steps, learning_rate=args.learning_rate,
                                 phase_hook=trace.phase, prepared_inputs=inputs)
        report_result(trace, args, result, readback)

    return execute
