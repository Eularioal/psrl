"""Run bounded author profiling and a common-backend policy comparison."""

import argparse
from science_tool_profiles import add_tool_arguments
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from prepare_rlinf_science_dynamic import DEFAULT_TOOL_EPOCHS


def main(args):
    default_arm_s = 3600 if args.steps == 10 else 1500
    max_arm_s = args.max_arm_s if args.max_arm_s is not None else default_arm_s
    if max_arm_s <= 150:
        raise ValueError("The arm budget must cover the 150-second cleanup reserve.")
    max_queue_s = max_arm_s * 5 + 180
    default_budget_s = 24000 if args.steps == 10 else 12000
    args.output.mkdir(exist_ok=False)
    state = {"status": "starting", "started_at": time.time(), "pid": os.getpid(),
             "completed": [], "retry_budget": 0, "max_arm_s": max_arm_s,
             "budget_s": default_budget_s + max(0, max_arm_s - default_arm_s) * 5}
    deadline = time.monotonic() + state["budget_s"]
    process = None

    def save():
        temporary = args.output / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(args.output / "status.json")

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    def run(name, command, limit):
        nonlocal process
        state.update(status=name, command=command, heartbeat_at=time.time())
        save()
        with (args.output / f"{name}.log").open("w") as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            state["child_pid"] = process.pid
            stage_deadline = min(deadline, time.monotonic() + limit)
            while process.poll() is None:
                if (args.output / "STOP").exists():
                    raise KeyboardInterrupt
                if time.monotonic() > stage_deadline:
                    raise TimeoutError(f"Author validation stage {name!r} exceeded its budget.")
                state["heartbeat_at"] = time.time()
                save()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        if process.returncode:
            raise RuntimeError(f"Author validation stage {name!r} exited with {process.returncode!r}.")
        state["completed"].append(name)
        save()

    try:
        calibration_protocol = json.loads((args.calibration / "protocol.json").read_text())
        if calibration_protocol["workload"] != args.workload:
            raise ValueError("Calibration and comparison workloads must match.")
        if calibration_protocol.get("tool_epochs", DEFAULT_TOOL_EPOCHS) != args.tool_epochs:
            raise ValueError("Calibration and comparison tool training epochs must match.")
        contract = calibration_protocol.get("profile_contract", {})
        if (contract.get("max_new_tokens", 96), contract.get("seq_length", 1024)) != (
            args.max_new_tokens, args.seq_length
        ):
            raise ValueError("Calibration and comparison generation budgets must match.")
        profile = getattr(args, "tool_profile", "classic")
        late_bind = getattr(args, "late_bind_containers", False)
        if contract.get("late_bind", False) != late_bind:
            raise ValueError("Calibration and comparison must use the same container binding policy.")
        if contract.get("tool_profile", "classic") != profile:
            raise ValueError("Calibration and comparison must use the same tool profile.")
        if args.integration:
            run("integration", ["bash", str(args.integration / "launch.sh")], 4680)
        if args.reuse_completed_calibration:
            state["calibration_reused"] = str(args.calibration)
        else:
            run("calibration", ["bash", str(args.calibration / "launch.sh")], 1680)
        run("plan", [str(args.native_python), str(Path(__file__).with_name("finish_author_profile.py")),
                     str(args.calibration), "--output", str(args.output / "author-plan.json")], 120)
        comparison = args.output / "comparison"
        workload_args = ["--workload", args.workload, "--tool-epochs", str(args.tool_epochs),
                         "--max-new-tokens", str(args.max_new_tokens), "--seq-length", str(args.seq_length)]
        for option, value in (("--nlp-assets", args.nlp_assets), ("--fineweb-source", args.fineweb_source)):
            if value is not None:
                workload_args.extend([option, str(value)])
        workload_args.extend(["--tool-profile", profile])
        if late_bind:
            workload_args.append("--late-bind-containers")
        workload_args.extend(["--env-binding", getattr(args, "env_binding", "default")])
        if getattr(args, "env_local_transformers", False):
            workload_args.append("--env-local-transformers")
        if getattr(args, "env_preload_bert", False):
            workload_args.append("--env-preload-bert")
        run("prepare_comparison", [sys.executable, str(Path(__file__).with_name("prepare_author_gpu_comparison.py")),
                                   "--output", str(comparison), "--author-repo", str(args.author_repo),
                                   "--node", args.node, "--stage", "comparison", "--steps", str(args.steps),
                                   "--max-arm-s", str(max_arm_s),
                                   *workload_args,
                                   "--plan", str(args.output / "author-plan.json"), "--wait-before-last-iter"], 180)
        run("comparison", ["bash", str(comparison / "launch.sh")], max_queue_s)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        state["finished_at"] = time.time()
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integration", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--native-python", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--steps", type=int, choices=(2, 10), default=2)
    add_tool_arguments(parser)
    parser.add_argument("--max-arm-s", type=int)
    parser.add_argument("--workload", choices=("vision", "language", "heterogeneous"), default="vision")
    parser.add_argument("--tool-epochs", type=int, default=DEFAULT_TOOL_EPOCHS)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--nlp-assets", type=Path)
    parser.add_argument("--fineweb-source", type=Path)
    parser.add_argument("--reuse-completed-calibration", action="store_true")
    main(parser.parse_args())
