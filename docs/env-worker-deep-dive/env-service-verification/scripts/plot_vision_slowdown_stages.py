"""Plot where wall-time differences occur in verified vision comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from update_vision_report import compare, snapshot

CASES = {
    "vision-startup-optimized-20261130/vision-2": "启动优化 2 步",
    "vision-startup-optimized-20261130/vision-10": "启动优化 10 步",
    "vision-cap8-20261130/vision-2": "八份预约 2 步",
    "vision-cap8-20261130/vision-10": "八份预约 10 步",
    "vision-startup-order-20261130/order-a-2": "静态先跑 2 步",
}
STAGES = {
    "init": ("初始化", "#d28e39"),
    "wait": ("训练中等轨迹", "#3c80a7"),
    "non_wait": ("训练中其余时间", "#6ba196"),
    "other": ("其他及清理", "#8b79a5"),
}


def main():
    cases = snapshot()["cases"]
    rows = []
    for key, label in CASES.items():
        arms = cases[key]["arms"]
        delta = compare(arms["command_static"], arms["command_elastic"])
        delta["non_wait"] = delta["train"] - delta["wait"]
        rows.append((label, delta))

    plt.rcParams.update({"font.family": "Droid Sans Fallback", "svg.fonttype": "none", "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=100)
    fig.subplots_adjust(left=0.19, right=0.96, top=0.80, bottom=0.27)
    for index, (label, delta) in enumerate(rows):
        left = right = 0
        for stage, (name, color) in STAGES.items():
            width = delta[stage]
            ax.barh(
                index,
                width,
                left=right if width >= 0 else left,
                color=color,
                height=0.57,
                label=name if index == 0 else None,
            )
            if width >= 0:
                right += width
            else:
                left += width
        ax.text(right + 2, index, f"总差 +{delta['total']:.1f}s", va="center", fontsize=10)
    ax.axvline(0, color="#414f5a", linewidth=0.8)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[row[0] for row in rows],
        xlim=(-12, 142),
        xlabel="完整方案相对同轮 Command 静态的用时变化（秒）",
    )
    ax.tick_params(labelsize=11)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.23), ncol=4, frameon=False, fontsize=10)
    fig.suptitle("同为视觉任务，额外耗时落在不同阶段", fontsize=17, y=0.96)
    fig.text(0.05, 0.865, "右边表示完整方案更久，左边表示更短。五行是各自同轮的单次对照。", fontsize=11)
    destination = Path(__file__).resolve().parents[2] / "experiments/vision-slowdown-stages"
    for extension in (".png", ".svg"):
        fig.savefig(destination.with_suffix(extension))
    plt.close(fig)


if __name__ == "__main__":
    main()
