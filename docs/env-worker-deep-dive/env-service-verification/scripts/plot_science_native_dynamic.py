"""Explain portable Science state and the native scheduling comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")


def main():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 8), ylim=(0, 5.6))
    ax.axis("off")

    def label(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=FONT, fontsize=size, va="center", **kwargs)

    def box(x, y, w, h, color, value):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.04",
                                   facecolor=color, edgecolor="#61748a"))
        label(x + w / 2, y + h / 2, value, ha="center")

    label(.25, 5.28, "Science 多轮轨迹如何接入原生 RLinf 动态调度", 16)
    label(.25, 4.88, "实验接线示意：原生调度代码保持原样，任务状态由适配层携带", 11)
    label(.25, 4.45, "① 轨迹 A：已完成的工具保留结果，后续生成继续执行", 13)
    stages = [("模型选\n学习率", "#dceefa"), ("GPU 训练\n写 A.pt", "#ffdfae"),
              ("模型读\n训练反馈", "#dceefa"), ("GPU 评分\n读 A.pt", "#ffdfae"),
              ("模型总结\n轨迹完成", "#dceefa")]
    for i, (value, color) in enumerate(stages):
        x = .3 + 1.52 * i
        box(x, 3.48, 1.25, .65, color, value)
        if i < 4:
            ax.annotate("", (x + 1.50, 3.80), (x + 1.25, 3.80),
                        arrowprops={"arrowstyle": "->", "color": "#526171"})
    box(.3, 2.60, 7.35, .55, "#e2f1dc", "迁移携带：任务 A 的身份、当前阶段、token、A.pt 路径")
    label(.3, 2.25, "工具执行中遇迁移：先完成该命令，再交接轨迹；完成的命令只执行一次。", 11)
    label(.25, 1.82, "② 本轮对照：相同任务与后端，只切换作者动态调度", 13)
    for i, (name, color) in enumerate([("训练", "#e6d9ef"), ("生成", "#dceefa"),
                                      ("生成", "#dceefa"), ("概率重算", "#f1ebcd"),
                                      ("工具", "#ffdfae"), ("工具", "#ffdfae"),
                                      ("工具", "#ffdfae"), ("工具", "#ffdfae")]):
        box(.3 + .93 * i, .98, .80, .52, color, f"GPU {i}\n{name}")
    label(.3, .64, "静态组保持以上分区；动态组由作者策略调整 GPU 0–3 的角色。", 11)
    label(.3, .29, "每组 2 步 × 16 题 × 2 轨迹 = 64 轨迹；每条含 2 工具命令、3 模型请求。", 11)
    target = ROOT / "docs/_static/img/science-native-dynamic"
    fig.savefig(target.with_suffix(".png"))
    fig.savefig(target.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
