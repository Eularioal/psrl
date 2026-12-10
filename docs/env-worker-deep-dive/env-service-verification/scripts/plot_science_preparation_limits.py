"""Illustrate separate CPU preparation, ready-buffer and GPU admission limits."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch, Rectangle

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main():
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100, sharex=True)
    fig.subplots_adjust(left=.08, right=.97, bottom=.26, top=.73, hspace=.68)
    fig.text(.03, .955, "提前准备的目标：衔接 GPU，准备进程也有自己的上限", fontproperties=FONT, fontsize=16)
    fig.text(.03, .90, "教学：同样 A～D 四条命令，CPU 准备 4 秒＋GPU 执行 6 秒。",
             fontproperties=FONT, fontsize=12)
    fig.text(.03, .85, "两份 GPU 名额；准备最多两条；假设两阶段重叠时各自耗时保持不变。",
             fontproperties=FONT, fontsize=11)
    colors = {"CPU 准备": "#e9b56b", "GPU 执行": "#6b9dca", "就绪等待": "#78b6a1"}
    layouts = [
        ("原顺序：先占 GPU 名额，再准备；全部在 20 秒结束", [
            [(0, 4, "CPU 准备"), (4, 6, "GPU 执行")],
            [(0, 4, "CPU 准备"), (4, 6, "GPU 执行")],
            [(10, 4, "CPU 准备"), (14, 6, "GPU 执行")],
            [(10, 4, "CPU 准备"), (14, 6, "GPU 执行")],
        ]),
        ("分开限额：准备最多 2、就绪等待最多 2、GPU 最多 2；16 秒结束", [
            [(0, 4, "CPU 准备"), (4, 6, "GPU 执行")],
            [(0, 4, "CPU 准备"), (4, 6, "GPU 执行")],
            [(4, 4, "CPU 准备"), (8, 2, "就绪等待"), (10, 6, "GPU 执行")],
            [(4, 4, "CPU 准备"), (8, 2, "就绪等待"), (10, 6, "GPU 执行")],
        ]),
    ]
    for panel, (ax, (title, rows)) in enumerate(zip(axes, layouts)):
        for y, segments in enumerate(rows):
            for start, length, phase in segments:
                ax.broken_barh([(start, length)], (y - .32, .64), facecolor=colors[phase])
            gpu_start = segments[0][0] if panel == 0 else next(s for s, _, p in segments if p == "GPU 执行")
            end = segments[-1][0] + segments[-1][1]
            ax.add_patch(Rectangle((gpu_start, y - .34), end - gpu_start, .68,
                                   fill=False, edgecolor="#314d67", linewidth=1.2))
        ax.set_yticks(range(4), ["A", "B", "C", "D"])
        ax.set_ylim(3.5, -.5)
        ax.set_xlim(0, 21)
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        ax.tick_params(labelsize=11)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, fontproperties=FONT, fontsize=11, loc="left", pad=8)
    axes[1].set_xlabel("从四条命令同时就绪开始计时／秒", fontproperties=FONT, fontsize=11)
    handles = [Patch(facecolor=color, label=phase) for phase, color in colors.items()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.07, .105), ncol=3, prop=FONT, frameon=False)
    fig.text(.03, .085, "深色边框＝持有 GPU 许可；绿色等待只保留进程和主存，释放准备名额。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .025, "示意为设计：CPU 准备与 GPU 同时推进；真实竞争会改变阶段耗时，需实测选额度。",
             fontproperties=FONT, fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-preparation-limits.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
