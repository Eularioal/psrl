"""Resume frozen partition arms after bounded GPU availability checks."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


class StopRequested(Exception):
    pass


class SignalInbox:
    """Record sender metadata while honoring explicit termination requests."""

    def __init__(self, path):
        self.path = path
        self.signals = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}
        self.previous = signal.pthread_sigmask(signal.SIG_BLOCK, self.signals)

    def poll(self):
        info = signal.sigtimedwait(self.signals, 0)
        if info is None:
            return
        event = dict(
            at=time.time(),
            signal=info.si_signo,
            sender_pid=info.si_pid,
            sender_uid=info.si_uid,
            code=info.si_code,
            receiver_pid=os.getpid(),
        )
        try:
            event["sender_command"] = Path(f"/proc/{info.si_pid}/cmdline").read_text().replace("\0", " ")
        except OSError:
            event["sender_command"] = None
        with self.path.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if info.si_signo != signal.SIGHUP:
            raise StopRequested(f"Received signal {info.si_signo!r} from PID {info.si_pid!r}.")


def spawn(command, **kwargs):
    # Children restore normal signal delivery before executing their entry point.
    bootstrap = (
        "import os,signal,sys; "
        "signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP}); "
        "signal.signal(signal.SIGHUP,signal.SIG_IGN); os.execvpe(sys.argv[1],sys.argv[1:],os.environ)"
    )
    return subprocess.Popen([sys.executable, "-c", bootstrap, *command], start_new_session=True, **kwargs)


def observe(expected_uuids):
    """Treat missing telemetry and resident model processes as unavailable resources."""
    row = {"at": time.time(), "idle": False}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        gpus = {}
        for line in result.stdout.splitlines():
            uuid, memory, utilization = (item.strip() for item in line.split(","))
            gpus[uuid] = {"memory_mib": float(memory), "utilization": float(utilization)}
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        model_processes = []
        for path in Path("/proc").iterdir():
            if not path.name.isdigit():
                continue
            try:
                title = (path / "cmdline").read_text().split("\0")[0]
                if title.startswith(("VLLM::", "ray::FusedWorker", "ray::PSRL_vLLMHttpServer")):
                    model_processes.append({"pid": int(path.name), "title": title})
            except OSError:
                pass
        row.update(gpus=gpus, compute_processes=processes, resident_model_processes=model_processes)
        row["idle"] = (
            set(gpus) == set(expected_uuids)
            and all(item["memory_mib"] < 64 and item["utilization"] == 0 for item in gpus.values())
            and not processes.strip()
            and not model_processes
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        row["error"] = repr(error)
    return row


def verified_complete(arm, record, expected):
    """Reuse only an audited result whose workload and frozen source still match."""
    if not (
        record.get("status") == "complete"
        and record.get("work_verified")
        and record.get("physical_release_verified")
        and record.get("work") == expected
    ):
        return False
    if not (arm / "analysis.json").is_file():
        raise RuntimeError(f"Missing analysis for completed arm {str(arm)!r}.")
    verify_source(arm)
    return True


def verify_source(arm):
    manifest = json.loads((arm / "source-manifest.json").read_text())
    changed = [
        name
        for name, digest in manifest.items()
        if hashlib.sha256((arm / "source" / name).read_bytes()).hexdigest() != digest
    ]
    if changed:
        raise RuntimeError(f"Frozen source changed in {str(arm)!r}: {changed!r}.")


def archive_incomplete(arm):
    names = [
        "fixed",
        "resident",
        "driver.log",
        "owned-processes.json",
        "supervisor.json",
        "analysis.json",
        "handover.json",
        "container-preflight.json",
        "final-resource-check.json",
        "arm-result.json",
        "user-stop.json",
        "queue-driver.log",
    ]
    present = [name for name in names if (arm / name).exists()]
    if present:
        archive = arm / "attempts" / time.strftime("%Y%m%d-%H%M%S")
        archive.mkdir(parents=True, exist_ok=False)
        for name in present:
            shutil.move(str(arm / name), archive / name)


def run_worker(root, case, name):
    sys.path.insert(0, str(root / "runner"))
    from expanded_partition_batch import ARMS, run_arm

    protocol = json.loads((root / case / "protocol.json").read_text())
    arm = root / case / name
    result = run_arm(arm, ARMS[name][0], protocol["expected"])
    save(arm / "arm-result.json", result)
    if not verified_complete(arm, result, protocol["expected"]):
        raise RuntimeError("The arm did not pass completion and physical release checks.")


def main(config_path):
    config = json.loads(config_path.read_text())
    root = Path(config["root"])
    state_path = root / "poll-queue.json"
    lock = open(config["lock_path"], "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inbox = SignalInbox(root / "poll-signals.jsonl")
    started = time.time()
    deadline = started + config["total_budget_s"]
    wait_remaining = config["wait_budget_s"]
    state = dict(
        status="starting",
        pid=os.getpid(),
        started_at=started,
        deadline=deadline,
        wait_budget_s=wait_remaining,
        completed=[],
        skipped=[],
        node=config["node"],
        stop_file=str(root / "STOP"),
        claim="Advisory lock only. Not a platform GPU reservation.",
    )
    lock.seek(0)
    lock.truncate()
    lock.write(json.dumps(dict(state, root=str(root))))
    lock.flush()
    save(state_path, state)
    child = None
    initial_observation_complete = False
    try:
        for case in config["cases"]:
            case_root = root / case
            protocol = json.loads((case_root / "protocol.json").read_text())
            previous = (
                json.loads((case_root / "status.json").read_text()) if (case_root / "status.json").exists() else {}
            )
            records = previous.get("arms", {})
            for name in protocol["arms"]:
                arm = case_root / name
                if verified_complete(arm, records.get(name, {}), protocol["expected"]):
                    state["skipped"].append(f"{case}/{name}")
                    continue
                state.update(active_case=case, active_arm=name, status="waiting_for_idle")
                stable_required = (
                    config["stable_idle_s"] if initial_observation_complete
                    else config.get("initial_stable_idle_s", config["stable_idle_s"])
                )
                stable_since = None
                next_probe = 0
                wait_started = time.monotonic()
                while True:
                    inbox.poll()
                    if (root / "STOP").exists():
                        raise StopRequested("The experiment STOP file exists.")
                    now = time.time()
                    elapsed = time.monotonic() - wait_started
                    if now >= deadline or elapsed >= wait_remaining:
                        raise TimeoutError("The bounded resource waiting budget expired.")
                    if now >= next_probe:
                        row = observe(config["gpu_uuids"])
                        with (root / "poll-observations.jsonl").open("a") as stream:
                            stream.write(json.dumps(row) + "\n")
                        stable_since = (stable_since or now) if row["idle"] else None
                        state.update(
                            last_probe=row,
                            wait_remaining_s=wait_remaining - elapsed,
                            idle_since=stable_since,
                            heartbeat_at=now,
                        )
                        save(state_path, state)
                        if stable_since is not None and now - stable_since >= stable_required:
                            break
                        next_probe = now + config["poll_s"]
                    time.sleep(1)
                wait_remaining -= time.monotonic() - wait_started
                initial_observation_complete = True
                verify_source(arm)
                archive_incomplete(arm)
                state.update(status="preparing", heartbeat_at=time.time())
                save(state_path, state)
                with (root / "poll-prepare.log").open("a") as log:
                    child = spawn(config["prepare_command"], stdout=log, stderr=subprocess.STDOUT)
                    monitor(child, inbox, root, state, state_path, min(deadline, time.time() + 180))
                if child.returncode:
                    raise RuntimeError(f"Runtime preparation failed with code {child.returncode!r}.")
                state["status"] = "running"
                with (arm / "queue-driver.log").open("w") as log:
                    child = spawn(
                        [sys.executable, str(Path(__file__).resolve()), "--worker", str(root), case, name],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=config["repo"],
                    )
                    monitor(
                        child,
                        inbox,
                        root,
                        state,
                        state_path,
                        min(deadline, time.time() + protocol["arm_budget_s"] + 180),
                    )
                result_path = arm / "arm-result.json"
                record = (
                    json.loads(result_path.read_text())
                    if result_path.exists()
                    else {
                        "status": "failed",
                        "exit_code": child.returncode,
                        "error": "Worker exited without an audited result.",
                    }
                )
                records[name] = record
                case_state = dict(status="running", arms=records, updated_at=time.time())
                save(case_root / "status.json", case_state)
                if child.returncode or not verified_complete(arm, record, protocol["expected"]):
                    case_state["status"] = "failed"
                    save(case_root / "status.json", case_state)
                    raise RuntimeError("Stop after an incomplete arm. No automatic training retry.")
                state["completed"].append(f"{case}/{name}")
                child = None
                sys.path.insert(0, str(root / "runner"))
                from expanded_partition_batch import save_comparison

                save_comparison(case_root, case_state)
            case_state = dict(status="complete", arms=records, finished_at=time.time())
            save(case_root / "status.json", case_state)
            # The existing analyzer preserves the established timing boundaries.
            sys.path.insert(0, str(root / "runner"))
            from expanded_partition_batch import save_comparison

            save_comparison(case_root, case_state)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped" if isinstance(error, StopRequested) else "failed", error=repr(error))
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = "Owned worker did not exit within 120 seconds."
    finally:
        state.update(finished_at=time.time(), heartbeat_at=time.time())
        save(state_path, state)
        if child is None or child.poll() is not None:
            with (root / "poll-cleanup.log").open("a") as log:
                try:
                    subprocess.run(config["cleanup_command"], stdout=log, stderr=subprocess.STDOUT, timeout=45)
                except subprocess.SubprocessError as error:
                    state["cleanup_error"] = repr(error)
                    save(state_path, state)


def monitor(child, inbox, root, state, state_path, deadline):
    state["child_pid"] = child.pid
    while child.poll() is None:
        inbox.poll()
        if (root / "STOP").exists():
            raise StopRequested("The experiment STOP file exists.")
        if time.time() >= deadline:
            raise TimeoutError("The child execution budget expired.")
        state["heartbeat_at"] = time.time()
        save(state_path, state)
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--worker", nargs=3, metavar=("ROOT", "CASE", "ARM"))
    args = parser.parse_args()
    if args.worker:
        run_worker(Path(args.worker[0]), *args.worker[1:])
    elif args.config:
        main(args.config)
    else:
        parser.error("Supply --config or --worker.")
