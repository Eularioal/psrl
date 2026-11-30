"""Explain the checkpoint, parameter service and initial model weight pull."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def main():
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 800), ylim=(580, 0))
    ax.axis("off")

    def box(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="white"))

    def arrow(start, end, color="#4c78a8"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=color, linewidth=2))

    def tensors(x, y, color):
        for index in range(5):
            box(x + index * 24, y, 20, 23, color)

    ax.text(25, 33, "初始权重：先在参数服务备好，再由模型进程取走", fontsize=16)
    ax.text(25, 66, "沿用八卡实验：2张训练卡＋3张推理卡＋3张环境卡。示意图，无耗时比例。")
    box(25, 93, 170, 128, "#edf0f4")
    ax.text(40, 120, "磁盘上的检查点", fontsize=14)
    tensors(43, 142, "#8da9c4")
    ax.text(40, 193, "保存初始策略参数")
    ax.text(40, 213, "此时尚未训练更新", fontsize=11)
    arrow((197, 151), (267, 151))
    ax.text(211, 135, "读入", fontsize=11)
    box(270, 93, 505, 155, "#e7eff7")
    ax.text(285, 120, "③ 参数服务（PS）：保管、分发策略权重", fontsize=14)
    box(285, 135, 221, 94, "#f6f9fc")
    box(530, 135, 230, 94, "#f6f9fc")
    ax.text(300, 157, "训练侧使用的布局")
    tensors(300, 172, "#5884b0")
    ax.text(545, 157, "推理侧使用的布局")
    tensors(545, 172, "#7c9bca")
    ax.text(300, 218, "同一份初始策略参数，按需要组织存放", fontsize=11)
    ax.plot([25, 775], [270, 270], color="#41927f", linestyle="--")
    ax.text(25, 261, "表中的「广播完成」", color="#24715f", fontsize=12)
    ax.text(25, 301, "④ 接着：把权重取到实际训练／推理进程，确认模型版本，再接通Env控制")
    arrow((300, 318), (192, 367))
    arrow((645, 318), (603, 367))
    ax.text(325, 345, "初始拉取：权重搬到模型进程", fontsize=11)
    box(25, 368, 330, 112, "#eaf1f8")
    box(415, 368, 360, 112, "#eaf1f8")
    ax.text(40, 391, "训练模型进程：以后做策略更新")
    ax.text(430, 391, "vLLM推理进程：为Agent生成回答")
    for x in (66, 205):
        box(x, 407, 105, 52, "#adc5df")
        ax.text(x + 52, 429, "训练GPU", ha="center")
        ax.text(x + 52, 449, "装入权重", ha="center", fontsize=11)
    for x in (433, 548, 663):
        box(x, 407, 98, 52, "#adc5df")
        ax.text(x + 49, 429, "推理GPU", ha="center")
        ax.text(x + 49, 449, "装入权重", ha="center", fontsize=11)
    box(25, 498, 750, 62, "#e5f0eb")
    ax.text(40, 522, "另有3张环境GPU：执行Agent的工具命令，由EnvRouter检查容量后准入。")
    ax.text(40, 546, "环境任务可能加载自己的模型。这不属于上方策略权重的初始分发。", fontsize=12)
    output = Path(__file__).resolve().parents[2] / "experiments/startup-weight-terms"
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
