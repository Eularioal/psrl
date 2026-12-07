"""Plot completed real-training arms with preparation, policy loop and remaining time."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from summarize_command_pool_training import LABELS


def main(root, font):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=str(font)).get_name(),
            "font.size": 12,
            "svg.fonttype": "path",
        }
    )
    data = json.loads((root / "training-summary.json").read_text())["arms"]
    names = [name for name in LABELS if name in data]
    fig, ax = plt.subplots(figsize=(8, 4.7), dpi=100)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.68, bottom=0.26)
    fig.text(0.035, 0.93, "真实 PSRL：完整作业时间对照", fontsize=21, weight="bold")
    fig.text(0.035, 0.85, "每组 2 step · 80 条轨迹 · 160 条 GPU 命令 · 240 次真实模型请求", fontsize=12)
    largest = 0
    for i, name in enumerate(names):
        row = data[name]
        phases = [
            row["initialization_s"],
            row["training_s"],
            row["launch_to_cleanup_s"] - row["initialization_s"] - row["training_s"],
        ]
        left = 0
        for j, (value, color) in enumerate(zip(phases, ["#bbc7d4", "#288a80", "#e8ae4c"])):
            ax.barh(
                i,
                value,
                left=left,
                color=color,
                height=0.6,
                label=["初始化", "训练循环（含等样本）", "其余时间"][j] if i == 0 else None,
            )
            if value > 70:
                ax.text(left + value / 2, i, f"{value:.1f}", ha="center", va="center", fontsize=12)
            left += value
        largest = max(largest, left)
        ax.text(left + 8, i, f"{left:.1f}s", va="center", fontsize=12)
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, largest * 1.15)
    ax.set_xlabel("从启动到清理 / 秒")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.3, 1.02), fontsize=11)
    fig.text(0.035, 0.10, "同一节点、代码与资源上限；各组顺序单次测量，完成并验收后才入图。", fontsize=11)
    fig.text(0.035, 0.045, "新组同时采用原生容器提供者与命令级复用，图中差值归整体接入方案。", fontsize=11)
    for ext in ["png", "svg"]:
        fig.savefig(root / f"training-comparison.{ext}", facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--font", type=Path, required=True)
    args = p.parse_args()
    main(args.root, args.font)
