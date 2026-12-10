"""Continue bounded calibration, real policy acceptance and paired comparisons offline."""

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from collect_rollout_resource_profiles import collect
from prepare_rlinf_science_dynamic import COMMIT
from prepare_rollout_resource_comparison import main as prepare


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_preparation_host(author_repo):
    """Validate local preparation assets before spending time on remote GPU execution."""
    repository = Path(author_repo).resolve()
    if not repository.is_dir():
        raise ValueError(
            f"Preparation host {socket.gethostname()!r} has no author checkout at {str(repository)!r}. "
            "Run the supervisor on the host containing the pinned checkout. "
            "Remote GPU execution does not make its local temporary paths available here."
        )
    subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", COMMIT + "^{commit}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return dict(host=socket.gethostname(), author_repo=str(repository), author_commit=COMMIT)


def stop_remote(node, destination):
    """Signal this queue's validated timeout supervisor and let its runner clean up."""
    script = (
        "import os,signal; from pathlib import Path; "
        f"root=Path({str(destination)!r}); "
        "pid=int((root/'remote-supervisor.pid').read_text()); "
        "command=Path('/proc/%s/cmdline'%pid).read_bytes().split(bytes([0])); "
        "assert str(root/'launch.sh').encode() in command, 'Supervisor identity mismatch'; "
        "os.kill(pid,signal.SIGTERM)"
    )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", node, shlex.join(["python3", "-c", script])],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def main(args):
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    started = time.time()
    state = {
        "status": "waiting_for_calibration",
        "started_at": started,
        "pid": os.getpid(),
        "node": args.node,
        "completed": [],
        "retry_budget": 0,
        "deadline": started + 48000,
    }
    write(root / "status.json", state)

    def check():
        if (root / "STOP").exists() or time.time() > state["deadline"]:
            raise RuntimeError("The study was stopped or exhausted its complete time budget.")
        state["heartbeat_at"] = time.time()
        write(root / "status.json", state)

    child = None
    destination = None

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        state["preparation_host"] = validate_preparation_host(args.author_repo)
        write(root / "status.json", state)
        calibration_deadline = time.time() + 9000
        while True:
            check()
            queues = [json.loads((root / "queue.json").read_text()) for root in args.calibration]
            if all(queue["status"] == "complete" for queue in queues):
                break
            if any(queue["status"] == "failed" for queue in queues) or time.time() > calibration_deadline:
                raise RuntimeError("Independent calibration failed or exceeded its bounded waiting budget.")
            time.sleep(15)
        profile = root / "measured-profile.json"
        collect(args.calibration, profile)
        state["completed"].append("calibration")
        acceptance = None
        calibration_protocol = json.loads((args.calibration[0] / "protocol.json").read_text())
        assets = calibration_protocol["workload_assets"]
        # The five-arm two-step acceptance also supplies the bounded short comparison.
        for stage, steps in (("policy_acceptance", 2), ("comparison", 10)):
            check()
            destination = root / f"{stage}-{steps}"
            state.update(status="preparing", active_case=destination.name)
            write(root / "status.json", state)
            prepare(
                SimpleNamespace(
                    output=destination,
                    author_repo=args.author_repo,
                    node=args.node,
                    stage=stage,
                    steps=steps,
                    groups=args.groups,
                    profile=profile,
                    acceptance=acceptance,
                    frozen_round=args.calibration[0],
                    workload=calibration_protocol["workload"],
                    nlp_assets=Path(assets["nlp_assets"]) if assets["nlp_assets"] else None,
                    fineweb_source=Path(assets["fineweb_source"]) if assets["fineweb_source"] else None,
                )
            )
            limit = json.loads((destination / "protocol.json").read_text())["max_queue_s"] + 180
            remote = shlex.join(
                [
                    "sh",
                    "-c",
                    "echo $$ > "
                    + shlex.quote(str(destination / "remote-supervisor.pid"))
                    + "; exec "
                    + shlex.join(["timeout", "-k", "60", str(limit), "bash", str(destination / "launch.sh")]),
                ]
            )
            with (destination / "supervisor.log").open("w") as log:
                child = subprocess.Popen(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", args.node, remote],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                state.update(status="running", ssh_pid=child.pid, stage_deadline=time.time() + limit + 90)
                while child.poll() is None:
                    check()
                    if time.time() > state["stage_deadline"]:
                        raise TimeoutError("The remote queue exceeded its complete stage budget.")
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f"The {stage!r} queue exited with code {child.returncode!r}.")
            receipt = destination / "resource-acceptance.json"
            if not json.loads(receipt.read_text())["accepted"]:
                raise RuntimeError("The real execution audit did not accept this stage.")
            if stage == "policy_acceptance":
                acceptance = receipt
            state["completed"].append(destination.name)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            try:
                stopped = stop_remote(args.node, destination)
                state["remote_stop"] = {"exit_code": stopped.returncode, "stderr": stopped.stderr}
            except Exception as error:
                state["remote_stop"] = {"error": repr(error)}
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            state["remote_cleanup_boundary"] = "The remote timeout and per-arm ownership cleanup remain bounded."
        state["finished_at"] = time.time()
        write(root / "status.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", nargs="+", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, default=Path("/tmp/psrl-native-baselines-20261204/rlinf"))
    parser.add_argument("--node", required=True)
    parser.add_argument("--groups", type=int, default=16)
    main(parser.parse_args())
