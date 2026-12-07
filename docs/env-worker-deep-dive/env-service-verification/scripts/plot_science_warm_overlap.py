"""Explain proposed CPU container warmup overlap with explicit teaching timings."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main():
    fig, ax = plt.subplots(figsize=(8, 5.3), dpi=100)
    fig.subplots_adjust(left=.20, right=.96, top=.72, bottom=.31)
    lanes = [(3, 0, 100, "#8ab7df", "模型准备"),
             (2, 100, 12, "#e8b36c", "容器"),
             (1, 0, 100, "#8ab7df", "模型准备"),
             (0, 0, 12, "#e8b36c", "容器")]
    for y, start, duration, color, label in lanes:
        ax.barh(y, duration, left=start, height=.62, color=color)
        ax.text(start + duration / 2, y, label, ha="center", va="center", fontproperties=FONT, fontsize=12)
    ax.axvline(100, color="#3b8f66", ls="--", lw=1)
    ax.annotate("共同就绪 112 秒", xy=(112, 2), xytext=(68, 2.55),
                arrowprops={"arrowstyle": "->", "color": "#555"}, fontproperties=FONT, fontsize=12)
    ax.annotate("共同就绪 100 秒", xy=(100, 1), xytext=(68, .45),
                arrowprops={"arrowstyle": "->", "color": "#3b8f66"}, fontproperties=FONT, fontsize=12)
    ax.set_yticks([3, 2, 1, 0], ["串行：模型", "串行：环境", "重叠：模型", "重叠：环境"],
                  fontproperties=FONT, fontsize=12)
    ax.set_xlim(0, 120)
    ax.set_xlabel("从同一作业入口开始计时／秒", fontproperties=FONT, fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    fig.text(.04, .94, "下一项候选：模型启动时，把 CPU 容器也准备好", fontproperties=FONT, fontsize=17)
    fig.text(.04, .86, "教学假设：模型准备 100 秒、环境准备 12 秒，两者的 CPU／I/O 互不拖慢。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .80, "两行一组，模型与容器都就绪后才能执行首条 GPU 工具。", fontproperties=FONT, fontsize=11)
    fig.text(.04, .19, "串行：100＋12＝112 秒；重叠：取两项完成时间的较大值，即 100 秒。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .12, "Command 容器先保留 CPU／主存，GPU 额度在实际命令执行时再申请。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .05, "实现状态：已有有界预热接口；共同底座当前 warm_size＝0，重叠方案待验证。",
             fontproperties=FONT, fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-warm-overlap.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
