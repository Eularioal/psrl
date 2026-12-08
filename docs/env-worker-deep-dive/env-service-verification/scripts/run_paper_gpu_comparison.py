"""Run the two bounded comparison lengths after disconnect and retain partial results."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def summarize(root, state):
    cases = {}
    for steps in (2, 10):
        case = root / f"g48-{steps}"
        path = case / "common-comparison.json"
        if not path.exists() and any(case.glob("*/status.json")):
            try:
                result = subprocess.run(
                    [sys.executable, str(case / "source/audit_science_common_backend.py"), str(case)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if result.returncode:
                    cases[str(steps)] = dict(status="audit_failed", error=result.stderr[-2000:])
                    continue
            except subprocess.SubprocessError as error:
                cases[str(steps)] = dict(status="audit_failed", error=repr(error))
                continue
        cases[str(steps)] = json.loads(path.read_text()) if path.exists() else {"status": "pending"}
    save(
        root / "completed-summary.json",
        dict(
            status=state["status"],
            cases=cases,
            error=state.get("error"),
            formal_paper_comparison=False,
            scope="Runnable public RLinf and Algorithm 2 ablation versus Env controls; no complete paper claim.",
        ),
    )
    lines = [
        "# 真实 GPU 五组对照\n",
        "本轮比较公开 RLinf 动态策略与 DynaRL 请求排序消融，完整论文分卡仍待接通。\n",
        f"状态：{state['status']}；原始条件见 plan.json 与各档 protocol.json。\n",
        "| 训练步数 | 方法 | 状态 | 启动至清理（秒） |\n|---|---|---|---|\n",
    ]
    labels = json.loads((root / "plan.json").read_text())["labels"]
    for steps, case in cases.items():
        for name, row in case.get("arms", {}).items():
            duration = row.get("group_entry_to_cleanup_s")
            value = f"{duration:.2f}" if duration is not None else "—"
            lines.append(f"| {steps} | {labels[name]} | {row['status']} | {value} |\n")
    if state.get("error"):
        lines.append("\n停止原因：" + state["error"] + "\n")
    (root / "experiment-summary.md").write_text("".join(lines))


def run(root):
    plan = json.loads((root / "plan.json").read_text())
    state = dict(status="running", started_at=time.time(), pid=os.getpid(), completed=[])
    child = None
    deadline = time.monotonic() + plan["max_total_s"]
    try:
        for steps in (2, 10):
            case = root / f"g48-{steps}"
            sys.path.insert(0, str(case / "source"))
            from experiment_source import manifest

            protocol = json.loads((case / "protocol.json").read_text())
            if manifest(case / "source") != protocol["source_manifest"]:
                raise ValueError("Frozen source changed before launch.")
            state.update(active_case=f"g48-{steps}")
            case_deadline = min(deadline, time.monotonic() + protocol["max_queue_s"])
            with (case / "launch.log").open("w") as log:
                child = subprocess.Popen(
                    ["bash", str(case / "launch.sh")], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                state["child_pid"] = child.pid
                while child.poll() is None:
                    state["heartbeat_at"] = time.time()
                    save(root / "status.json", state)
                    if time.monotonic() >= case_deadline or (root / "STOP").exists():
                        raise TimeoutError("The comparison reached its deadline or STOP marker.")
                    time.sleep(5)
                if child.returncode:
                    raise RuntimeError(f"Comparison length {steps} exited with {child.returncode}.")
            result = json.loads((case / "common-comparison.json").read_text())
            if result["status"] != "complete":
                raise RuntimeError("The completed case did not pass its workload and cleanup audit.")
            for name in plan["arms"]:
                samples = [
                    json.loads(line) for line in (case / name / "container-limits.jsonl").read_text().splitlines()
                ]
                if any("violation" in row for row in samples) or not any(row.get("containers") for row in samples):
                    raise ValueError(f"No valid container-limit evidence for {name}.")
            state["completed"].append(f"g48-{steps}")
            child = None
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = True
        state["finished_at"] = time.time()
        save(root / "status.json", state)
        summarize(root, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    run(parser.parse_args().root.resolve())
