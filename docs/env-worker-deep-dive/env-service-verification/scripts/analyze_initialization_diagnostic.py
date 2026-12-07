"""Audit identical startup-only arms and retain nonoverlapping wall-time boundaries."""

import argparse
import ast
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LABELS = ["入口预检", "driver到trainer", "数据准备", "工作组与网关", "Router创建", "协调器准备",
          "PS工作组准备", "模型初始化", "初始权重", "控制连接与进入fit", "管理器连接至就绪"]
MARKS = ["Initialized major ray trainer", "Initializing WorkerGroup", "Session router launched",
         "Env service router created", "Launched rollout server init", "Initializing actor model",
         "All workers' models initialized", "[End Event] INIT - Initial pull", "Initialized tracking logger"]


def analyze_arm(arm, policy):
    """Require completion, zero dispatch and verified physical release for one arm."""
    design = json.loads((arm / "design.json").read_text())
    if not design["args"].get("initialization_only"):
        raise ValueError("Only initialization diagnostic arms are supported.")
    supervisor = json.loads((arm / "supervisor.json").read_text())
    if supervisor["status"] != "complete" or not supervisor.get("physical_release_verified"):
        raise ValueError(f"Initialization is not complete for {policy!r}.")
    run = arm / design["args"]["mode"]
    status = json.loads((run / "status.json").read_text())
    ready = json.loads((run / "initialization-ready.json").read_text())
    work = json.loads((arm / "analysis.json").read_text())
    if work["steps"] or any(work[key] for key in ("episodes_started", "commands_completed", "queries_completed")):
        raise ValueError("Startup diagnostics must contain no dispatched work.")
    lines = next((run / "psrl_logs").glob("*/MainRayTrainer.log")).read_text().splitlines()

    def mark(needle):
        line = next(line for line in lines if needle in line)
        return datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").replace(
            tzinfo=ZoneInfo("Asia/Shanghai")
        ).timestamp()

    events = {event["stage"]: event["at"] for event in status["startup_events"]}
    points = [status["started_at"], events["driver_launched"], *map(mark, MARKS), ready["ready_at"]]
    durations = [end - start for start, end in zip(points, points[1:])]
    if min(durations) < 0 or len(durations) != len(LABELS):
        raise ValueError("Startup wall boundaries must be ordered and complete.")
    timers = [line for line in lines if any(key in line for key in (
        "Startup GPU control", "Env GPU control handle readiness", "Env GPU admission activation",
        "Startup agent manager", "Startup reward manager", "Startup pipeline manager", "Env GPU control runtime:",
    ))]
    runtime_line = next((line for line in timers if "Env GPU control runtime:" in line), None)
    runtime = ast.literal_eval(runtime_line.split("Env GPU control runtime: ", 1)[1].removesuffix(".")) if runtime_line else None
    return {
        "control_runtime": runtime,
        "policy": policy, "arm_entry_to_ready_s": sum(durations),
        "supervisor_launch_to_ready_s": ready["ready_at"] - supervisor["started_at"],
        "ready_to_cleaned_s": supervisor["finished_at"] - ready["ready_at"],
        "stages_s": dict(zip(LABELS, durations)), "readiness_timers": timers,
        "physical_release_verified": True, "actual_work": {"steps": 0, "episodes": 0, "commands": 0, "requests": 0},
        "model": design["args"]["model"], "configured_steps": design["args"]["steps"],
        "groups_per_step": design["args"]["groups"], "gpu_layout": design["gpu_budget"],
        "manager_submitted_at": mark("Startup pipeline manager submission took"),
        "boundaries": dict(zip(["arm_entry", "driver_launched", *MARKS, "ready"], points)),
    }


def analyze(root):
    """Compare readiness, never reinterpret a diagnostic as completed training."""
    policies = ("command_static", "command_elastic", "episode_static")
    rows = [analyze_arm(root / "g20-2" / policy, policy) for policy in policies]
    manifests = [json.loads((root / "g20-2" / policy / "source-manifest.json").read_text())
                 for policy in policies]
    if not all(manifest == manifests[0] for manifest in manifests):
        raise ValueError("Diagnostic application and dependency sources must match across policies.")
    complete = next(row for row in rows if row["policy"] == "command_elastic")
    comparisons = {}
    for row in rows:
        if row is complete:
            continue
        delta = complete["arm_entry_to_ready_s"] - row["arm_entry_to_ready_s"]
        comparisons[row["policy"]] = {
            "full_minus_static_s": delta,
            "full_minus_static_fraction": delta / row["arm_entry_to_ready_s"],
            "within_target": delta <= max(10, .05 * row["arm_entry_to_ready_s"]),
        }
    result = {"scope": "Real GPU initialization only. Zero trajectories and training. Same-node sequential single runs.",
              "source_manifests_match": True, "rows": rows, "comparisons": comparisons}
    control = root / "g20-2/control_previous_full"
    if control.exists():
        before = analyze_arm(control, "control_previous_full")
        previous = json.loads((control / "source-manifest.json").read_text())
        changed = sorted(key for key in previous.keys() | manifests[0].keys()
                         if previous.get(key) != manifests[0].get(key))
        if changed != ["psrl/trainer/ppo/ray_trainer.py"]:
            raise ValueError("The manager order control must differ only in the trainer source.")
        for key in ("model", "configured_steps", "groups_per_step", "gpu_layout"):
            if before[key] != complete[key]:
                raise ValueError(f"Control configuration differs for {key!r}.")
        result["manager_order_control"] = before
        delta = complete["arm_entry_to_ready_s"] - before["arm_entry_to_ready_s"]
        result["manager_order_comparison"] = {
            "new_minus_previous_full_s": delta,
            "new_minus_previous_full_fraction": delta / before["arm_entry_to_ready_s"],
            "changed_files": changed,
        }
    transport_control = root / "g20-2/control_ray_full"
    if transport_control.exists():
        old = analyze_arm(transport_control, "control_ray_full")
        previous = json.loads((transport_control / "source-manifest.json").read_text())
        changed = sorted(key for key in previous.keys() | manifests[0].keys()
                         if previous.get(key) != manifests[0].get(key))
        expected = json.loads((root / "plan.json").read_text())["control_changed_files"]
        if changed != expected:
            raise ValueError("The transport control differs outside the recorded source changes.")
        for key in ("model", "configured_steps", "groups_per_step", "gpu_layout"):
            if old[key] != complete[key]:
                raise ValueError(f"Transport control configuration differs for {key!r}.")
        result["transport_control"] = old
        result["transport_comparison"] = {
            "new_minus_ray_full_s": complete["arm_entry_to_ready_s"] - old["arm_entry_to_ready_s"],
            "changed_files": changed,
        }
    repeat = root / "g20-2/command_elastic_repeat"
    if (repeat / "supervisor.json").exists():
        status = json.loads((repeat / "supervisor.json").read_text())
        if status["status"] == "complete":
            repeated_manifest = json.loads((repeat / "source-manifest.json").read_text())
            if repeated_manifest != manifests[0]:
                raise ValueError("Order repeat must preserve the same application and dependencies.")
            result["order_repeat"] = analyze_arm(repeat, "command_elastic_repeat")
    return result


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    groups = [(0,), (1, 2, 3, 4, 5), (6, 7), (8,), (9,), (10,)]
    names = ["入口预检", "进程与服务", "PS与模型", "初始权重", "控制连接", "管理器连接"]
    colors = ["#607d8b", "#298a9b", "#5473b8", "#49a68b", "#da8740", "#89599c"]
    labels = {"command_static": "Command静态", "command_elastic": "完整方案", "episode_static": "Episode静态"}
    rows = result["rows"]
    if "manager_order_control" in result:
        rows = [result["manager_order_control"], *rows]
        labels["control_previous_full"] = "完整·旧顺序"
        labels["command_elastic"] = "完整·再提前"
    if "transport_control" in result:
        rows = [*rows, result["transport_control"]]
        rows.sort(key=lambda row: row["boundaries"]["arm_entry"])
        labels["control_ray_full"] = "完整·Ray句柄"
        labels["command_elastic"] = "完整·控制接口"
    if "order_repeat" in result:
        rows = [*rows, result["order_repeat"]]
        rows.sort(key=lambda row: row["boundaries"]["arm_entry"])
        labels["command_elastic_repeat"] = "完整·末位复测"
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(left=.22, right=.96, top=.72, bottom=.28)
    for y, row in enumerate(rows):
        left = 0
        for group, name, color in zip(groups, names, colors):
            width = sum(row["stages_s"][LABELS[i]] for i in group)
            ax.barh(y, width, left=left, color=color, height=.5, label=name if y == 0 else None)
            left += width
        ax.text(left + 3, y, f"{left:.2f}s", va="center")
    ax.set(yticks=range(len(rows)), yticklabels=[labels[row["policy"]] for row in rows],
           xlabel="从组入口到派发前就绪（秒）", xlim=(0, max(row["arm_entry_to_ready_s"] for row in rows) * 1.22))
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("相同视觉配置：只初始化，不派发轨迹", fontsize=16)
    fig.legend(loc="upper center", bbox_to_anchor=(.53, .91), ncol=3, frameon=False, fontsize=11)
    scope = ("新三组同代码；旧顺序完整组只改管理器创建位置。同节点，各一次。"
             if "manager_order_control" in result else "三组同代码、同节点，各一次。")
    if "transport_control" in result:
        scope = "同场景、同节点；旧完整组只恢复Ray控制连接；按实际顺序排列。"
    if "order_repeat" in result:
        scope = "按实际运行顺序排列；新完整组复测未改代码；旧组仅改变创建顺序。"
    if "manager_order_control" in result and len(result["rows"]) == 1:
        scope = "仅新旧完整方案，同节点各一次；两个新版本静态组尚未完成。"
    fig.text(.04, .07, "Qwen3-8B；CIFAR-10＋COCO；3环境＋3推理＋2训练卡。\n"
             + scope + "\n实际训练步、轨迹、命令、模型请求均为0；仅验证初始化。", fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(output.with_suffix("." + suffix), dpi=100)
    plt.close(fig)

    full = next(row for row in result["rows"] if row["policy"] == "command_elastic")
    points = full["boundaries"]
    origin = points["Env service router created"]
    model = points["All workers' models initialized"] - origin
    weights = points["[End Event] INIT - Initial pull"] - origin
    ready = points["ready"] - origin
    managers = full["manager_submitted_at"] - origin
    timer = next((line for line in full["readiness_timers"] if "'elapsed_s':" in line), None)
    if timer is None:
        return
    imports = float(re.search(r"'elapsed_s': ([\d.]+)", timer)[1])
    control_wait = next(line for line in full["readiness_timers"] if "control handle readiness wait:" in line)
    control_wait_s = float(re.search(r"wait: ([\d.]+) seconds", control_wait)[1])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(left=.23, right=.96, top=.78, bottom=.25)
    for y, start, width, color, label in (
        (0, 0, model, "#5473b8", f"模型等共同准备 {model:.1f}s"),
        (0, model, weights-model, "#49a68b", f"权重\n{weights-model:.1f}s"),
        (1, 0, imports, "#da8740", f"导入\n{imports:.1f}s"),
        (2, managers, ready-managers, "#89599c", f"准备、等待与接线\n{ready-managers:.1f}s"),
    ):
        ax.barh(y, width, left=start, height=.55, color=color)
        ax.text(start+width/2,y,label,ha="center",va="center",color="white",fontsize=11)
    ax.annotate("已准备好，继续等待权重与安全检查", xy=(imports,1), xytext=(imports+8,1.03),
                fontsize=11, va="center")
    ax.axvline(ready,color="#ab3c3c",linestyle="--")
    ax.text(ready+2,2,f"就绪\n{ready:.1f}s",va="center",color="#ab3c3c",fontsize=11)
    ax.set(yticks=[0,1,2],yticklabels=["模型与权重", "Router控制", "CPU管理器"],ylim=(2.7,-.7),
           xlim=(0,ready+28),xlabel="从 Router 创建完成起的秒数（真实 GPU 初始化）")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.15)
    fig.suptitle("控制导入提前完成，管理器的等待另计",fontsize=16)
    fig.text(.04,.85,"完整方案实测；相同 Qwen3-8B＋视觉数据配置，无轨迹与训练。",fontsize=12)
    fig.text(.04,.06,
             f"Router 创建前另有 {origin-points['arm_entry']:.2f}s，未隐藏在图外的总计中。\n"
             f"各行重叠执行，不能相加。权重就绪后控制等待{control_wait_s:.3f}s，准入检查保留。\n"
             "所有条件齐备后，本次诊断直接退出；正式训练才会继续派发轨迹。",fontsize=11)
    for suffix in ("png","svg"):
        fig.savefig(output.with_name(output.name+"-timeline").with_suffix("."+suffix),dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    (args.root / "initialization-comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.figure:
        plot(result, args.figure)
