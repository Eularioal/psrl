"""Illustrate checkpoint shard identity and a two-to-four-worker restore."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


def main(args):
    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=str(args.font)).get_name(),
        "svg.fonttype": "path",
    })
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 800), ylim=(580, 0))
    ax.axis("off")
    colors = ["#92c5de", "#86cbb2", "#f5cf79", "#c3ade2"]

    def label(x, y, text, size=12, **kwargs):
        ax.text(x, y, text, fontsize=size, va="center", **kwargs)

    def cells(x, y, indices, width):
        for i, index in enumerate(indices):
            ax.add_patch(Rectangle((x + i * width, y), width - 3, 27,
                                   facecolor=colors[index // 2], edgecolor="white"))
            label(x + (i + 0.5) * width, y + 13, str(index), ha="center")

    label(24, 28, "分布式检查点：先记住状态的位置，再按新布局恢复", 17, weight="bold")
    label(24, 60, "教学示例：只展示 Adam 一阶矩 m 的 8 个元素，编号 0～7", 12)
    label(24, 88, "权重、二阶矩 v 等状态有各自的布局与记录，按配置分别恢复。", 11)
    label(24, 124, "① 保存时：2 个训练进程，各持有 m 的一半", 14, weight="bold")
    for x, name, indices in [(40, "GPU A / rank 0", range(4)), (420, "GPU B / rank 1", range(4, 8))]:
        label(x, 157, name, 12)
        cells(x, 173, indices, 76)
    ax.annotate("", xy=(400, 236), xytext=(400, 209),
                arrowprops={"arrowstyle": "->", "color": "#58758b", "lw": 2})
    ax.add_patch(FancyBboxPatch((24, 242), 752, 116, boxstyle="round,pad=0.5,rounding_size=10",
                               facecolor="#eef3f8", edgecolor="#a8bbcd"))
    label(40, 264, "② 持久化文件＋位置说明", 14, weight="bold")
    label(40, 294, "文件 A：m[0:4] 的值", 12)
    label(420, 294, "文件 B：m[4:8] 的值", 12)
    label(40, 326, "元数据：张量名=m，完整长度=8，每块的起点、长度、类型", 12)
    ax.annotate("", xy=(400, 392), xytext=(400, 365),
                arrowprops={"arrowstyle": "->", "color": "#58758b", "lw": 2})
    label(24, 416, "③ 恢复时：4 个进程各声明要哪两格，再读取对应数据", 14, weight="bold")
    for i in range(4):
        x = 28 + i * 196
        label(x, 448, f"新 GPU {i}：[{2*i}:{2*i+2}]", 12)
        cells(x, 465, range(2 * i, 2 * i + 2), 77)
    label(24, 523, "结果：m 的 8 个值保持相同，负责保存它们的进程变了。", 12)
    label(24, 552, "训练接续还需步数、优化器和数据进度。在线扩容另需迁移与通信组协调。", 11)
    for suffix in ("png", "svg"):
        fig.savefig(args.output.with_suffix("." + suffix), dpi=100, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
