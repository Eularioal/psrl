"""Account for complete startup intervals from the nine completed pressure arms."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "results/vision-memory-cleanup-20261202"
FIGURES = BASE.parent / "experiments"
LABELS = ["入口预检", "driver到trainer构造", "数据准备", "工作组和网关", "EnvRouter创建",
          "协调器准备", "PS工作组准备", "模型初始化", "初始权重传递", "控制句柄剩余等待",
          "采样管理器准备", "首轨迹观察"]


def audit():
    """Use consecutive wall boundaries so parallel model timings are not double counted."""
    rows = []
    for case in ("g20-2", "p80-2", "p84-2"):
        for arm, mode in (("episode_static", "fixed"), ("command_static", "fixed"),
                          ("command_elastic", "resident")):
            path = ROOT / case / arm / mode
            status = json.loads((path / "status.json").read_text())
            events = {event["stage"]: event["at"] for event in status["startup_events"]}
            log = next((path / "psrl_logs").glob("*/MainRayTrainer.log"))
            lines = log.read_text().splitlines()

            def mark(needle):
                line = next(line for line in lines if needle in line)
                return datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").replace(
                    tzinfo=ZoneInfo("Asia/Shanghai")
                ).timestamp()

            endpoints = [status["started_at"], events["driver_launched"],
                         mark("Initialized major ray trainer"), mark("Initializing WorkerGroup"),
                         mark("Session router launched"), mark("Env service router created"),
                         mark("Launched rollout server init"), mark("Initializing actor model"),
                         mark("All workers' models initialized"), mark("[End Event] INIT - Initial pull"),
                         mark("Initialized tracking logger"), mark("Starting rollout coordinator"),
                         events["first_episode_observed"]]
            values = [end - start for start, end in zip(endpoints, endpoints[1:])]
            rows.append(dict(case=case, arm=arm, stages_s=dict(zip(LABELS, values)),
                             boundaries=endpoints, init_s=sum(values)))
    (ROOT / "startup-detailed-audit.json").write_text(json.dumps(
        dict(labels=LABELS, rows=rows, scope="Consecutive wall intervals, not exclusive component CPU times."),
        ensure_ascii=False, indent=2,
    ))
    return rows


def plot(rows):
    """Show the measured slowdown separately from a proposed overlap's ideal limit."""
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    groups = [(0,), (1, 2, 3, 4, 5), (6, 7), (8,), (9,), (10, 11)]
    names = ["入口预检", "进程、数据与控制服务", "PS与模型启动", "初始权重传递", "控制连接剩余等待", "采样管理器与首轨迹"]
    colors = ["#607d8b", "#298a9b", "#5473b8", "#49a68b", "#da8740", "#89599c"]
    pair = [next(row for row in rows if row["case"] == "g20-2" and row["arm"] == arm)
            for arm in ("command_static", "command_elastic")]
    values = np.array([[sum(row["stages_s"][LABELS[i]] for i in group) for group in groups] for row in pair])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), gridspec_kw={"height_ratios": [1, 2]})
    fig.subplots_adjust(left=.27, right=.96, top=.82, bottom=.16, hspace=.58)
    left = np.zeros(2)
    for index, (name, color) in enumerate(zip(names, colors)):
        axes[0].barh([0, 1], values[:, index], left=left, color=color, label=name)
        left += values[:, index]
    axes[0].set(yticks=[0, 1], yticklabels=["Command 静态", "完整方案"], xlim=(0, 710), xlabel="累计初始化秒数")
    axes[0].invert_yaxis()
    for y, end in enumerate(left):
        axes[0].text(end + 6, y, f"{end:.2f}", va="center")
    delta = values[1] - values[0]
    axes[1].barh(range(6), delta, color=colors)
    axes[1].set(yticks=range(6), yticklabels=names, xlim=(0, 82), xlabel="完整方案比 Command 静态多用的秒数")
    axes[1].invert_yaxis()
    for y, value in enumerate(delta):
        axes[1].text(value + 1, y, f"+{value:.2f}", va="center")
    fig.suptitle("多出的181.53秒：公共启动变慢，另有25秒控制等待", fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .94), ncol=3, frameon=False, fontsize=10)
    fig.text(.04, .025, "零压力两步实测。同一应用源码，顺序运行。分段互不重叠。\n公共阶段变慢已有日志，CPU调度、共享存储和缓存各自贡献尚无历史采样可区分。", fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"memory-startup-breakdown.{extension}", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.subplots_adjust(left=.25, right=.96, top=.81, bottom=.24)
    for y, start, duration, color in [(0, 0, 20, "#49a68b"), (1, 0, 45, "#da8740"), (2, 45, 64, "#89599c"),
                                      (4, 0, 20, "#49a68b"), (5, 0, 45, "#da8740"), (6, 0, 64, "#89599c")]:
        ax.barh(y, duration, left=start, color=color, height=.65)
        ax.text(start + duration / 2, y, f"{duration}s", ha="center", va="center", color="white")
    ax.set(yticks=[0, 1, 2, 4, 5, 6], yticklabels=["原顺序：初始权重", "控制连接", "CPU管理器",
                                                 "新顺序：初始权重", "控制连接", "CPU管理器"],
           xlim=(0, 120), xlabel="从模型就绪起，经过的秒数（局部区间）")
    ax.invert_yaxis()
    ax.text(110, 2, "109s", va="center")
    ax.text(65, 6, "64s 后才派发", va="center")
    fig.suptitle("可优化的是等待顺序：准备管理器，不提前执行任务", fontsize=15)
    fig.text(.04, .06, "教学上限：用本轮局部实测取整，假定并行不会互相拖慢。\n原先 max(20,45)+64=109s，新顺序 max(20,45,64)=64s。\n理想节省45s。实际收益必须重新实测，不能直接从历史总时间扣除。", fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"pipeline-manager-overlap.{extension}", dpi=100)


if __name__ == "__main__":
    plot(audit())
