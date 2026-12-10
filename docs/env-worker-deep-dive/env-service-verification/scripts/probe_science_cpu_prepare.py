"""Measure Science CPU preparation with process time, scheduling and cgroup evidence."""

import argparse
import importlib.util
import json
import os
import resource
import time
from pathlib import Path


def snapshot():
    paths = ["/proc/self/io", "/proc/self/schedstat", "/proc/self/cgroup"]
    bases = [Path(p) for p in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup")]
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if "cpu" in controllers.split(","):
            for mount in bases[:2]:
                current = mount / group.lstrip("/")
                while current != mount:
                    bases.append(current)
                    current = current.parent
    for base in dict.fromkeys(bases):
        paths += [f"{base}/{name}" for name in (
            "cpu.stat", "cpu.cfs_quota_us", "cpu.cfs_period_us", "cpu.max", "cpuacct.usage")]
    files = {}
    for name in paths:
        try:
            files[name] = Path(name).read_text().strip()
        except OSError as error:
            files[name] = {"error": str(error)}
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"at": time.time(), "monotonic": time.monotonic(), "process_cpu_s": time.process_time(),
            "usage": {key: getattr(usage, key) for key in (
                "ru_utime", "ru_stime", "ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw", "ru_maxrss")},
            "files": files}


def main(args):
    if args.gate:
        Path(args.output + ".ready").write_text(str(os.getpid()))
        deadline = time.monotonic() + 45
        while not Path(args.gate).exists():
            if time.monotonic() > deadline:
                raise TimeoutError("CPU trace barrier exceeded 45 seconds.")
            time.sleep(0.02)
    result = {"pid": os.getpid(), "benchmark": args.benchmark, "python": os.sys.executable,
              "threads": {key: os.environ.get(key) for key in (
                  "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}, "phases": []}

    def measured(name, fn):
        before = snapshot()
        try:
            return fn()
        finally:
            after = snapshot()
            result["phases"].append({"phase": name, "before": before, "after": after,
                                     "wall_s": after["monotonic"] - before["monotonic"],
                                     "cpu_s": after["process_cpu_s"] - before["process_cpu_s"]})

    torch = measured("torch_import", lambda: __import__("torch"))
    result["torch_source"] = torch.__file__
    result["torch_version"] = torch.__version__
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only probe initialized CUDA.")

    def load_vision():
        spec = importlib.util.spec_from_file_location("science_vision", "/study/examples/mlgym_bench/vision.py")
        vision = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vision)
        return vision

    vision = measured("module_load", load_vision)
    task = Path("/benchmark") / args.benchmark
    data = measured("prepare_inputs", lambda: vision.prepare_inputs("train", task / "public", task / "private"))
    result.update(status="complete", input_shape=list(data["images"]["train_x"].shape),
                  cuda_initialized=torch.cuda.is_initialized())
    if result["cuda_initialized"]:
        raise RuntimeError("Input preparation initialized CUDA.")
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "complete", "output": args.output}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--gate", help="Optional local barrier for host syscall tracing before import.")
    main(parser.parse_args())
