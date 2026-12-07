"""Update the research report with audited results from the current vision queues."""

import argparse
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

from build_env_scheduling_report import DEFAULT_FONT, DEFAULT_OUTPUT, EXPERIMENTS, REPORT, export
from report_experiment_modules import module_report, plot_modules

DOCS = EXPERIMENTS.parent
RESULTS = DOCS / "env-service-verification/results"
STATE = RESULTS / "vision-report-monitor-20261130"
BATCHES = {
    "vision-queue-g20-repeat-20261130": ("每步20组复测完整先跑", ("g20-2", "g20-10")),
    "vision-queue-g20-20261130": ("排队压力每步20组", ("g20-2", "g20-10")),
    "vision-queue-g40-20261130": ("排队压力每步40组", ("g40-2", "g40-10")),
    "vision-startup-optimized-20261130": ("启动优化", ("vision-2", "vision-10")),
    "vision-cap8-20261130": ("每卡八份", ("vision-2", "vision-10")),
    "vision-startup-order-20261130": ("顺序复测", ("order-a-2", "order-b-2", "vision-10")),
    "vision-cap4-20261130": ("每卡四份", ("vision-2", "vision-10")),
    "vision-layout42-20261130": ("四环境两推理", ("vision-2", "vision-10")),
    "vision-layout51-20261130": ("五环境一推理", ("vision-2", "vision-10")),
    "vision-mechanisms-20261130": ("机制消融", ("vision-2", "vision-10")),
    "vision-calibration-20261130": (
        "同机分卡校准", tuple(f"e{6-r}r{r}-{s}" for s in (2, 10) for r in (3, 2, 1))
    ),
    "vision-startup-services-20261130": (
        "服务启动", tuple(f"{v}-{s}" for s in (2, 10) for v in ("serial", "overlap"))
    ),
    "vision-startup-smoke-20261130": ("本机启动回归", ("vision-2",)),
}
ARMS = {"episode_static": "Episode 静态", "command_static": "Command 静态", "command_elastic": "完整方案"}
STATIC = ("episode_static", "command_static")
TERMINAL = {"complete", "failed", "stopped"}
CHECKS = [
    "work_verified",
    "physical_release_verified",
    "hold_mode_verified",
    "placement_verified",
    "benchmarks_verified",
]
TIMES = ("initialization_s", "training_s", "launch_to_cleanup_s", "wait_for_gen_s")


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def atomic_text(path, contents):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(contents)
    os.chmod(stream.name, path.stat().st_mode & 0o777 if path.exists() else 0o644)
    os.replace(stream.name, path)


def snapshot():
    cases = {}
    queues = {}
    for batch, (name, names) in BATCHES.items():
        base = RESULTS / batch
        queue = read(base / "poll-queue.json") or {}
        queues[batch] = {key: queue.get(key) for key in ("status", "error", "cleanup_pending", "cleanup_error")}
        if queues[batch]["status"] not in TERMINAL:
            queues[batch]["status"] = "active"
        for case in names:
            path = base / case
            protocol = read(path / "protocol.json")
            if not protocol:
                continue
            expected = protocol["expected"]
            comparison = read(path / "comparison.json") or {}
            verified = {}
            for arm, metrics in comparison.get("arms", {}).items():
                stamp = read(path / arm / "arm-result.json") or {}
                if (
                    metrics.get("work") != expected
                    or stamp.get("work") != expected
                    or stamp.get("status") != "complete"
                    or not all(stamp.get(check) for check in CHECKS)
                ):
                    continue
                if not all(key in metrics for key in TIMES):
                    continue
                verified[arm] = metrics
            label = f"{name} {expected['steps']} 步"
            if protocol.get("study") == "calibration":
                layout = protocol["gpu_layout"]
                label += f"（{len(layout['dedicated_environment'])} 环境＋{len(layout['rollout'])} 推理）"
            if protocol.get("study") == "startup":
                label += "（串行）" if case.startswith("serial") else "（重叠）"
            if case.startswith("order-"):
                label += "（静态先跑）" if case == "order-a-2" else "（完整先跑）"
            cases[f"{batch}/{case}"] = {
                "label": label,
                "gpu_layout": protocol["gpu_layout"],
                "expected": expected,
                "status": (read(path / "status.json") or {}).get("status"),
                "arms": verified,
            }
    return {"cases": cases, "queues": queues}


def compare(base, method):
    init, train, total, wait = (method[key] - base[key] for key in TIMES)
    return {
        "init": init,
        "train": train,
        "total": total,
        "wait": wait,
        "other": total - init - train,
        "pct": 100 * total / base["launch_to_cleanup_s"],
    }


def timing(metrics):
    if not metrics:
        return "待核验"
    return "／".join(f"{metrics[key]:.2f}" for key in TIMES[:3])


def describe_delta(seconds):
    return f"{'多' if seconds >= 0 else '少'} {abs(seconds):.2f} 秒"


def overview(data):
    lines = [
        "同一行三组使用同一轮的冻结代码和任务。普通视觉每步 10 个题目组，新到达压力批每步 20 或 40 组。"
        "每组两条轨迹，每条轨迹含两条 GPU 命令和三次模型请求。普通两步累计 40 条轨迹、80 条命令、120 次请求，"
        "十步分别为 200、400 和 600。20 组和 40 组压力的累计工作量分别是普通档的两倍、四倍。"
        "表格仅收录完成量、持卡方式和物理清理核验通过的成绩。",
        "",
        "**表 2f　视觉复测与压力对照。** 各时间格依次为初始化／训练 step 合计／启动至物理清理，单位秒。"
        "借卡列为实际次数。",
        "",
        "| 批次 | Episode 静态 | Command 静态 | 完整方案 | 借卡 |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in data["cases"].values():
        arms = case["arms"]
        cells = [timing(arms.get(a)) for a in ARMS]
        count = arms.get("command_elastic", {}).get("borrow_count", "—")
        lines.append(f"| {case['label']} | {' | '.join(cells)} | {count} |")
    lines += [
        "",
        "**表 2g　完整方案相对 Command 静态的耗时差。** 正数表示完整方案更慢。"
        "等轨迹计入训练，剩余时间包含计时边界之间的工作及清理，单位秒。",
        "",
        "| 批次 | 初始化 | 训练 | 其中等轨迹 | 剩余时间 | 总差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case in data["cases"].values():
        arms = case["arms"]
        if "command_static" in arms and "command_elastic" in arms:
            delta = compare(arms["command_static"], arms["command_elastic"])
            cells = " | ".join(f"{delta[key]:+.2f}" for key in ("init", "train", "wait", "other", "total"))
            lines.append(f"| {case['label']} | {cells} |")
    ablations = [case for case in data["cases"].values()
                 if any(arm in case["arms"] for arm in ("command_shared", "command_lending"))]
    if ablations:
        lines += ["", "**机制消融。** 时间格同为初始化／训练／启动至清理，单位秒。",
                  "", "| 场景 | Command 静态 | 仅余量共享 | 仅整卡借用 | 完整方案 |",
                  "|---|---:|---:|---:|---:|"]
        for case in ablations:
            cells = [timing(case["arms"].get(arm)) for arm in
                     ("command_static", "command_shared", "command_lending", "command_elastic")]
            lines.append(f"| {case['label']} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def interpretations(data, *, new_only=False):
    lines = []
    for key, case in data["cases"].items():
        arms = case["arms"]
        if new_only and ("vision-startup-optimized" in key or "vision-cap8" in key or "/order-a-2" in key):
            continue
        if "command_elastic" not in arms:
            continue
        method = arms["command_elastic"]
        slower = [ref for ref in STATIC if ref in arms and compare(arms[ref], method)["total"] > 0]
        if not slower:
            continue
        ref = "command_static" if "command_static" in slower else slower[0]
        delta = compare(arms[ref], method)
        analysis = {arm: read(RESULTS / key / arm / "analysis.json") for arm in (ref, "command_elastic")}
        line = (
            f"**{case['label']}。** 相对 {ARMS[ref]}总时间{describe_delta(delta['total'])}（{delta['pct']:.2f}%），"
            f"初始化{describe_delta(delta['init'])}，等轨迹{describe_delta(delta['wait'])}。"
        )
        if all(analysis.values()):
            start, end = (analysis[arm] for arm in (ref, "command_elastic"))
            line += (
                f"每条命令平均准入等待 {start['environment_wait_s']['mean']:.2f}"
                f"→{end['environment_wait_s']['mean']:.2f} 秒，"
                f"命令平均全程 {start['environment_total_s']['mean']:.2f}"
                f"→{end['environment_total_s']['mean']:.2f} 秒，"
                f"请求 P95 {start['query_latency_s']['p95']:.2f}→{end['query_latency_s']['p95']:.2f} 秒。"
            )
        count = method.get("borrow_count")
        dedicated = {f"gpu-{i}" for i in case["gpu_layout"]["dedicated_environment"]}
        if count == 0 and set(method["command_placements"]) <= dedicated:
            line += "环境命令均在独立卡执行，借卡和推理同卡竞争可从这组差值中排除。"
        elif count:
            line += f"本轮成功借出 {count} 张卡。"
        line += f" [原始对照](../env-service-verification/results/{key}/comparison.json)"
        lines.append(line)
    return "\n\n".join(lines) + "\n"


def replace_block(path, content):
    begin = "<!-- vision-report-monitor:start -->"
    end = "<!-- vision-report-monitor:end -->"
    before, mark, trailing = path.read_text().partition(begin)
    if not mark or end not in trailing:
        raise ValueError(f"Missing report markers in {path}")
    atomic_text(path, f"{before}{begin}\n\n{content.strip()}\n\n{end}{trailing.split(end, 1)[1]}")


def refresh(data):
    import pymupdf

    table = overview(data)
    analysis = interpretations(data)
    detailed = next(EXPERIMENTS.glob("13-*.md"))
    plot_modules(data)
    replace_block(REPORT, module_report(data))
    replace_block(detailed, table + "\n#### 变慢的组落在哪些阶段\n\n" + analysis)
    with tempfile.TemporaryDirectory(dir=EXPERIMENTS) as directory:
        candidate = Path(directory) / DEFAULT_OUTPUT.name
        export(DEFAULT_FONT, candidate)
        with pymupdf.open(candidate) as pdf:
            pages = [page for page in pdf if "模块 A" in page.get_text()]
            if not pages:
                raise RuntimeError("Rendered report does not contain the current results table")
            pages[0].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(STATE / "latest-results-preview.png")
        os.replace(candidate, DEFAULT_OUTPUT)
    atomic_text(STATE / "published.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rebuild the report without starting experiments.")
    args = parser.parse_args()
    STATE.mkdir(exist_ok=True)
    with (STATE / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 12 * 3600
        while time.monotonic() < deadline:
            data = snapshot()
            if args.force or data != read(STATE / "published.json"):
                refresh(data)
                args.force = False
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "Published", flush=True)
            if not args.watch or all(v["status"] in TERMINAL for v in data["queues"].values()):
                return
            time.sleep(45)
        raise TimeoutError("Report monitoring reached its 12-hour deadline")


if __name__ == "__main__":
    main()
