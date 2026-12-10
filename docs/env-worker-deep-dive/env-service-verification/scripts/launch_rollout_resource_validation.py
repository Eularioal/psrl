"""Run prepared integration and calibration only when private nodes become idle."""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_rollout_resource_study import stop_remote, validate_preparation_host, write


def inspect_node(node):
    script = """
import json, subprocess
def query(options):
    return subprocess.check_output(['nvidia-smi'] + options, timeout=8, universal_newlines=True).strip()
processes = query(['--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'])
devices = [r.split(',') for r in query(['--query-gpu=index,uuid,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits']).splitlines()]
idle = not processes and len(devices) == 8 and all(float(r[2]) < 32 and float(r[3]) == 0 for r in devices)
print(json.dumps(dict(idle=idle, processes=processes, devices=devices)))
"""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", node, shlex.join(["python3", "-c", script])],
        capture_output=True,
        text=True,
        timeout=25,
        check=True,
    )
    return json.loads(result.stdout)


def node_for(root):
    protocol = json.loads((root / "protocol.json").read_text())
    return json.loads((root / protocol["arms"][0] / "tools.json").read_text())["node_ip"]


def start(root, node):
    if (root / "queue.json").exists():
        raise ValueError("A prepared queue already has execution evidence. Use a new attempt directory.")
    protocol = json.loads((root / "protocol.json").read_text())
    limit = protocol["max_queue_s"] + 180
    command = (
        "echo $$ > "
        + shlex.quote(str(root / "remote-supervisor.pid"))
        + "; exec "
        + shlex.join(["timeout", "-k", "60", str(limit), "bash", str(root / "launch.sh")])
    )
    with (root / "supervisor.log").open("w") as log:
        process = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", node, shlex.join(["sh", "-c", command])],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return dict(process=process, node=node, root=root, deadline=time.time() + limit + 90)


def validate_completed_integration(integration, calibrations):
    """Reuse completed GPU evidence only for unchanged execution sources and workload."""
    from experiment_source import manifest

    protocol = json.loads((integration / "protocol.json").read_text())
    receipt = json.loads((integration / "resource-acceptance.json").read_text())
    queue = json.loads((integration / "queue.json").read_text())
    if (protocol["stage"] != "integration" or receipt["stage"] != "integration"
            or not receipt["accepted"] or queue["status"] != "complete"
            or not receipt["rows"] or receipt["expected"] != protocol["expected"]):
        raise ValueError("Integration evidence is incomplete.")
    for row in receipt["rows"]:
        status = json.loads((integration / row["arm"] / "status.json").read_text())
        if (not row["complete"] or not row["workload"]["physical_release"]
                or status["status"] != "complete" or status["exit_code"] != 0
                or not status["physical_release"]):
            raise ValueError("Integration physical cleanup was not accepted.")
    if manifest(integration / "source") != protocol["source_manifest"]:
        raise ValueError("Accepted integration source changed.")
    for calibration in calibrations:
        candidate = json.loads((calibration / "protocol.json").read_text())
        if candidate["stage"] != "calibration":
            raise ValueError("Expected a calibration protocol.")
        for key in ("runtime_fingerprint", "policy_fingerprint"):
            if candidate[key] != receipt[key] or protocol[key] != receipt[key]:
                raise ValueError("Calibration differs from accepted execution or policy code.")
        for key in ("groups_per_step", "workload", "benchmarks", "source_manifest"):
            if candidate[key] != protocol[key]:
                raise ValueError("Calibration differs from the accepted integration contract.")
        if manifest(calibration / "source") != candidate["source_manifest"]:
            raise ValueError("Prepared calibration source changed.")
    return str(integration / "resource-acceptance.json")


def main(args):
    if args.wait_s <= 0:
        raise ValueError("Node waiting must have a positive finite budget.")
    args.integration = args.integration.resolve()
    args.calibration = [path.resolve() for path in args.calibration]
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    state = dict(
        status="waiting_for_idle_node",
        started_at=time.time(),
        pid=os.getpid(),
        completed=[],
        wait_budget_s=args.wait_s,
        retry_budget=0,
    )
    children = []
    study = None

    def check():
        if (root / "STOP").exists():
            raise KeyboardInterrupt
        state["heartbeat_at"] = time.time()
        write(root / "status.json", state)

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        state["preparation_host"] = validate_preparation_host(args.author_repo)
        phases = [("integration", [args.integration]), ("calibration", args.calibration)]
        if args.reuse_completed_integration:
            state["reused_integration"] = validate_completed_integration(args.integration, args.calibration)
            phases = phases[1:]
        for phase, queues in phases:
            pending = {path.resolve(): node_for(path) for path in queues}
            if len(set(pending.values())) != len(pending):
                raise ValueError("Concurrent calibration queues require distinct nodes.")
            waiting_deadline = time.time() + args.wait_s
            while pending or children:
                state.update(
                    status=phase, pending=[str(p) for p in pending], running=[str(c["root"]) for c in children]
                )
                check()
                for path, node in tuple(pending.items()):
                    try:
                        observed = dict(at=time.time(), node=node, **inspect_node(node))
                    except (subprocess.SubprocessError, ValueError) as error:
                        observed = dict(at=time.time(), node=node, idle=False, error=repr(error))
                    with (root / "node-observations.jsonl").open("a") as log:
                        log.write(json.dumps(observed) + "\n")
                    if observed["idle"]:
                        children.append(start(path, node))
                        del pending[path]
                for child in tuple(children):
                    process = child["process"]
                    if time.time() > child["deadline"]:
                        raise TimeoutError("A remote queue exceeded its complete execution budget.")
                    if process.poll() is None:
                        continue
                    receipt = child["root"] / "resource-acceptance.json"
                    if process.returncode or not receipt.exists() or not json.loads(receipt.read_text())["accepted"]:
                        raise RuntimeError(f"Real execution acceptance failed for {child['root']!s}.")
                    state["completed"].append(str(child["root"]))
                    children.remove(child)
                if pending and time.time() > waiting_deadline:
                    raise TimeoutError("Private nodes remained occupied through the bounded waiting budget.")
                if pending or children:
                    time.sleep(30)
        state["status"] = "policy_acceptance_and_comparison"
        state["running"] = []
        check()
        command = [
            sys.executable,
            str(Path(__file__).with_name("run_rollout_resource_study.py")),
            "--output",
            str(root / "study"),
            "--calibration",
            *map(str, args.calibration),
            "--node",
            node_for(args.integration),
            "--groups",
            str(args.groups),
            "--author-repo",
            str(args.author_repo),
        ]
        with (root / "study-supervisor.log").open("w") as log:
            study = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            deadline = time.time() + 48090
            while study.poll() is None:
                check()
                if time.time() > deadline:
                    raise TimeoutError("Policy acceptance and comparisons exceeded the total study budget.")
                time.sleep(30)
            if study.returncode:
                raise RuntimeError("The policy acceptance or subsequent comparison failed. See the study receipt.")
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped", error=repr(error))
        raise
    finally:
        for child in children:
            if child["process"].poll() is None:
                try:
                    stop_remote(child["node"], child["root"])
                except (subprocess.SubprocessError, OSError, ValueError) as error:
                    state.setdefault("cleanup_errors", []).append(repr(error))
                finally:
                    child["process"].terminate()
        if study is not None and study.poll() is None:
            study.terminate()
        state["finished_at"] = time.time()
        write(root / "status.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--integration", type=Path, required=True)
    parser.add_argument("--reuse-completed-integration", action="store_true")
    parser.add_argument("--calibration", nargs="+", type=Path, required=True)
    parser.add_argument("--wait-s", type=int, default=7200)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--author-repo", type=Path, default=Path("/tmp/psrl-native-baselines-20261204/rlinf"))
    main(parser.parse_args())
