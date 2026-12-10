"""Show CPU preparation and GPU admission for the same two commands."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch, Rectangle

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main():
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    fig.subplots_adjust(left=.19, right=.96, top=.70, bottom=.27)
    cpu, gpu, wait = "#8ab7df", "#91cba5", "#dedede"
    for y, start, kind, duration in [(3, 0, cpu, 8), (3, 8, gpu, 2),
                                    (2, 10, cpu, 8), (2, 18, gpu, 2),
                                    (1, 0, cpu, 8), (1, 8, gpu, 2),
                                    (0, 0, cpu, 8), (0, 8, wait, 2), (0, 10, gpu, 2)]:
        ax.barh(y, duration, left=start, height=.58, color=kind)
        label = "CPU 准备" if kind == cpu else "GPU" if kind == gpu else "等卡"
        ax.text(start + duration / 2, y, label, ha="center", va="center", fontproperties=FONT, fontsize=11)
    for y, start, duration in [(3, 0, 10), (2, 10, 10), (1, 8, 2), (0, 10, 2)]:
        ax.add_patch(Rectangle((start, y - .32), duration, .64, fill=False, ec="#c4504e", lw=1.8))
    ax.annotate("整批 20 秒", xy=(20, 2.35), xytext=(16, 3),
                arrowprops={"arrowstyle": "->", "color": "#9f3f3d"},
                fontproperties=FONT, fontsize=12, color="#9f3f3d")
    ax.text(12.5, 0, "整批 12 秒", va="center", fontproperties=FONT, fontsize=12, color="#357452")
    ax.axhline(1.5, color="#bbb", lw=.7)
    ax.set_yticks([3, 2, 1, 0], ["整条准入 A", "整条准入 B", "分段准入 A", "分段准入 B"],
                  fontproperties=FONT, fontsize=12)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlim(0, 21)
    ax.set_xlabel("两条命令同时提交，经过时间／秒", fontproperties=FONT, fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    fig.text(.04, .94, "先准备，再占 GPU 名额：省下的是串行等待", fontproperties=FONT, fontsize=17)
    fig.text(.04, .865, "教学假设：只剩 1 个 GPU 命令名额；A、B 各需 CPU 8 秒＋GPU 2 秒。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .81, "CPU 与主存够两条同时准备；容器已经就绪；忽略交接与归还成本。",
             fontproperties=FONT, fontsize=11)
    ax.legend(handles=[Patch(facecolor="none", edgecolor="#c4504e", linewidth=1.8,
                             label="红框：持有 GPU 执行名额")], loc="lower left", bbox_to_anchor=(0, 1.02),
              prop=FONT, frameon=False)
    fig.text(.04, .15, "整条准入：A 的 CPU 准备也挡住 B；分段准入：两条先并行准备，GPU 依次计算。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .095, "工作量相同：CPU 累计 16 秒、GPU 累计 4 秒；B 在第 8～10 秒保留主存等待。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .04, "已有 prepared 接口，Science 视觉实验已接入并完成真实 GPU 训练；图中为教学数字。",
             fontproperties=FONT, fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-cpu-gpu-pipeline.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
