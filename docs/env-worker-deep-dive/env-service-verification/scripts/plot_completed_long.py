"""Plot completed long comparisons from their recorded stage timings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results/partition-diverse-10-20261126"
plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100)
fig.subplots_adjust(left=0.2, right=0.82, top=0.83, bottom=0.13, hspace=0.85)
fig.suptitle("10步实测：训练与初始化分开，完整时间一起比较", fontsize=16)
for ax, case, title in zip(
    axes,
    ["high-memory", "vision-mix"],
    ["高显存AIME：完整方案相对Command少21.73%", "CIFAR-10＋COCO：完整方案相对Command少1.36%"],
):
    arms = json.loads((results / case / "comparison.json").read_text())["arms"]
    for i, name in enumerate(["episode_static", "command_static", "command_elastic"]):
        row = arms[name]
        total = row["launch_to_cleanup_s"]
        values = [row["initialization_s"], row["training_s"], total - row["initialization_s"] - row["training_s"]]
        left = 0
        for value, color, label in zip(
            values, ["#7ca8d0", "#67b79b", "#b9bec5"], ["初始化", "训练阶段", "其余及清理"]
        ):
            ax.barh(i, value, left=left, color=color, label=label if i == 0 else None)
            left += value
        ax.text(total + 25, i, f"{total:.1f}秒", va="center", fontsize=11)
    ax.set_yticks([0, 1, 2], ["Episode静态", "Command静态", "完整方案"])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=12, loc="left", pad=10)
    ax.set_xlabel("启动至清理，秒", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=10.5)
fig.text(0.03, 0.025, "每场景三组同工作量、顺序单次测量。两面板横轴范围不同，视觉微小差距尚待重复。", fontsize=10.5)
for suffix in ["png", "svg"]:
    fig.savefig(root.parent / f"experiments/partition-long-completed.{suffix}")
