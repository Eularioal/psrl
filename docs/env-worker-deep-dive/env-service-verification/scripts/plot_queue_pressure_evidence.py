"""Show observed queue reduction and job duration with distinct timing boundaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    base = Path(__file__).resolve().parents[1]
    root = base / "results/vision-mechanisms-20261130/vision-2"
    comparison = json.loads((root / "comparison.json").read_text())["arms"]
    arms = ["command_static", "command_elastic"]
    data = [json.loads((root / arm / "analysis.json").read_text()) for arm in arms]
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "svg.fonttype": "none", "font.size": 12})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=0.17, right=0.87, top=0.81, bottom=0.17, hspace=0.85)
    for ax in axes:
        ax.set_yticks([1, 0], ["Command 静态", "完整方案"])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(-0.55, 1.55)
    colors = ["#b87635", "#3889b3", "#719b7a"]
    for index, row in enumerate(data):
        y = 1 - index
        queue = row["environment_wait_s"]["mean"]
        compute = row["environment_compute_s"]["mean"]
        axes[0].barh(y, queue, color=colors[0], height=0.52, label="申请到准入" if index == 0 else None)
        axes[0].barh(y, compute, left=queue, color=colors[1], height=0.52,
                     label="程序实测计算" if index == 0 else None)
        axes[0].text(queue / 2, y, f"等待 {queue:.1f}", va="center", ha="center", color="white")
        axes[0].text(queue + compute + 0.5, y, f"计算 {compute:.1f}", va="center")
    axes[0].set_title("① 每条命令：排队减少，但计算时间增加", loc="left", fontsize=14)
    axes[0].set_xlim(0, 41)
    axes[0].set_xlabel("80 条 GPU 命令的平均秒数，未画准备和清理")
    for index, arm in enumerate(arms):
        row = comparison[arm]
        total = row["launch_to_cleanup_s"]
        segments = [row["initialization_s"], row["training_s"]]
        segments.append(total - sum(segments))
        left = 0
        for j, (name, duration) in enumerate(zip(["初始化", "训练", "其余阶段"], segments)):
            axes[1].barh(1 - index, duration, left=left, color=colors[j], height=0.52,
                         label=name if index == 0 else None)
            if j < 2:
                axes[1].text(left + duration / 2, 1 - index, f"{duration:.1f}",
                             va="center", ha="center", color="white")
            left += duration
        axes[1].text(total + 5, 1 - index, f"{total:.1f} 秒", va="center")
    axes[1].set_xlim(0, 570)
    axes[1].set_title("② 整个作业：训练稍快，初始化等抵消了收益", loc="left", fontsize=14)
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.21), ncol=3, frameon=False, fontsize=12)
    fig.suptitle("已有实测：有排队，也可能没有总时间收益", fontsize=17, y=0.97)
    fig.text(0.03, 0.88, "视觉混合，两步，3 环境＋3 推理＋2 训练卡；同节点顺序单次对照。", fontsize=12)
    fig.text(0.03, 0.03, "上图是单命令均值，下图是作业时间；并发命令的等待不能直接相加当作提速。", fontsize=11)
    target = base.parent / "experiments/queue-pressure-evidence"
    for suffix in (".png", ".svg"):
        fig.savefig(target.with_suffix(suffix))
    plt.close(fig)


if __name__ == "__main__":
    main()
