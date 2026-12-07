"""Read existing startup logs; compare stage boundaries across step counts and order."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "results/vision-startup-optimized-20261130"
FIGURE = BASE.parent / "experiments/startup-step-order"
LABELS = ["预检与 Ray", "主进程至训练器入口", "服务与数据准备", "训推模型准备", "权重同步至首轨迹"]
COLORS = ["#829bb6", "#e3a34d", "#7eab88", "#5584b0", "#a18bb7"]


def audit():
    rows = []
    manifests = []
    for steps in (2, 10):
        for arm, mode in (("command_static", "fixed"), ("command_elastic", "resident")):
            path = ROOT / f"vision-{steps}" / arm / mode
            status = json.loads((path / "status.json").read_text())
            events = {e["stage"]: e["at"] for e in status["startup_events"]}
            log = next(path.glob("psrl_logs/*/MainRayTrainer.log"))
            lines = log.read_text().splitlines()

            def mark(needle, lines=lines):
                line = next(line for line in lines if needle in line)
                return (
                    datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
                    .replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                    .timestamp()
                )

            endpoints = [
                status["started_at"],
                events["driver_launched"],
                mark("Initialized major ray trainer"),
                mark("Initializing actor model"),
                mark("All workers' models initialized"),
                events["first_episode_observed"],
            ]
            rows.append(
                {
                    "steps": steps,
                    "arm": arm,
                    "start_at": status["started_at"],
                    "stages_s": [b - a for a, b in zip(endpoints, endpoints[1:])],
                    "preflight_s": {
                        k: events[k + "_finished"] - events[k + "_started"]
                        for k in ("ray_init", "worker_imports", "config_preflight")
                    },
                }
            )
            manifests.append(json.loads((path.parent / "source-manifest.json").read_text()))
    assert all(value == manifests[0] for value in manifests)
    evidence = {
        "scope": "Same source and node. Wall-time intervals, not exclusive component CPU times. "
        "Step counts and execution order changed together. No causal cold-cache attribution.",
        "identical_source_files": len(manifests[0]),
        "stage_labels": LABELS,
        "rows": rows,
    }
    (ROOT / "startup-step-order-audit.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    return rows


def plot(rows):
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    fig.subplots_adjust(left=0.23, right=0.96, top=0.78, bottom=0.37)
    for index, row in enumerate(rows):
        left = 0
        for value, color in zip(row["stages_s"], COLORS):
            ax.barh(index, value, left=left, height=0.58, color=color)
            if value >= 40:
                ax.text(left + value / 2, index, f"{value:.0f}", ha="center", va="center", color="white")
            left += value
        ax.text(left + 4, index, f"{left:.1f}s", va="center", fontsize=11)
    ax.set(
        yticks=range(4),
        yticklabels=["两步 Command静态", "两步 完整方案", "十步 Command静态", "十步 完整方案"],
        xlim=(0, 440),
        xlabel="每组入口至观察到首条轨迹，累计秒数",
    )
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("初始化差值为何从 105.22 秒变成 3.06 秒？", fontsize=16, y=0.97)
    fig.text(0.04, 0.87, "同节点、同源码；两步完整方案先跑，十步 Command 静态先跑。", fontsize=12)
    fig.legend(
        handles=[Patch(color=color, label=label) for color, label in zip(COLORS, LABELS)],
        loc="lower left",
        bbox_to_anchor=(0.04, 0.14),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(0.04, 0.09, "两步的延迟分布在共同启动阶段；十步中这些阶段恢复接近。", fontsize=12)
    fig.text(0.04, 0.035, "观察结果支持启动波动；缓存、CPU 与存储各占多少，旧日志无法判定。", fontsize=11)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=100)
    fig.savefig(FIGURE.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    plot(audit())
