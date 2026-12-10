"""Run a bounded MLGym visual or language training and private scoring command."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ENTRY_STARTED = time.monotonic()


class PhaseTrace:
    """Emit completed and failed stages without waiting for task success."""

    def __init__(self, started=None, clock=time.monotonic, emit=None):
        self.clock = clock
        self.started = clock() if started is None else started
        self.emit = emit or (lambda row: print("PARTITION_PHASE=" + json.dumps(row), file=sys.stderr, flush=True))
        self.rows = []
        self.current = None
        self.synchronize = None

    def phase(self, name):
        # Charge pending CUDA work to the phase that submitted it.
        if self.synchronize is not None:
            self.synchronize()
        self.finish("complete")
        if name != "complete":
            self.current = {"phase": name, "started_s": self.clock() - self.started}
            self.emit({**self.current, "status": "started"})

    def finish(self, status, error=None):
        if self.current is None:
            return
        row = {**self.current, "status": status, "finished_s": self.clock() - self.started}
        row["elapsed_s"] = row["finished_s"] - row["started_s"]
        if error is not None:
            row["error_type"] = type(error).__name__
        self.rows.append(row)
        self.current = None
        self.emit(row)


def main():
    trace = PhaseTrace(ENTRY_STARTED)
    trace.phase("arguments")
    try:
        run(trace)
    except BaseException as error:
        trace.finish("failed", error)
        raise


def run(trace):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "verify"), required=True)
    parser.add_argument("--steps", type=int, required=True, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("/artifact/model.pt"))
    args = parser.parse_args()

    trace.phase("torch_import")
    import torch

    trace.phase("module_import")
    task_root = args.data_root.parent
    language = task_root.name in ("languageModelingFineWeb", "naturalLanguageInferenceMNLI")
    module_name = "nlp" if language else "vision"
    spec = importlib.util.spec_from_file_location(module_name, f"/study/examples/mlgym_bench/{module_name}.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    trace.phase("cuda_probe")
    readback = (torch.arange(32, device="cuda") + 1).sum().item()
    trace.synchronize = torch.cuda.synchronize
    options = {}
    if language:
        options = {"task": task_root.name, "model_root": task_root.parent / "bert",
                   "upstream_path": task_root / "upstream.py"}
    result = benchmark.evaluate(
        args.mode,
        data=task_root / "public",
        checkpoint=args.checkpoint,
        private=task_root / "private",
        epochs=args.steps,
        learning_rate=args.learning_rate,
        phase_hook=trace.phase,
        **options,
    )
    report_result(trace, args, result, readback)


def report_result(trace, args, result, readback):
    import torch

    trace.phase("result_reporting")
    finished = time.monotonic()
    compute = next(row for row in trace.rows if row["phase"] == f"{args.mode}_compute")
    result.update(
        cuda_readback=readback,
        timing_schema=2,
        task_wall_s=finished - trace.started,
        phases=trace.rows.copy(),
        preparation_s=compute["started_s"],
        compute_s=compute["elapsed_s"],
        prepared_monotonic_s=trace.started + compute["started_s"],
        finished_monotonic_s=trace.started + compute["finished_s"],
        peak_mb=torch.cuda.max_memory_allocated() / 1024**2,
    )
    if args.mode == "train":
        result["updates"] = result["optimizer_updates"]
    else:
        result.setdefault("metric_name", "accuracy" if "accuracy" in result else "BLEU-4")
    print("PARTITION_RESULT=" + json.dumps(result), flush=True)
    trace.finish("complete")


if __name__ == "__main__":
    main()
