"""Show the current CPU parameter service and the initial and updated weight paths."""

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

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontsize=size, color="#263b50", va="center", **kwargs)

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white"))

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, color="#527ca5", linewidth=2))

    text(25, 30, "当前单机实验：PS在CPU主存，模型在各自GPU显存", 16)
    text(25, 62, "nixl_cpu表示权重存储使用CPU内存。PS没有单独占一张GPU。")
    box(25, 98, 140, 110, "#edf0f4")
    text(38, 122, "共享存储", 14)
    text(38, 151, "模型文件")
    text(38, 179, "初始策略V0")
    box(205, 93, 570, 374, "#edf3f8")
    text(223, 115, "同一台八卡机器：本次实验的私有节点", 14)
    box(220, 139, 540, 163, "#dbe8f5")
    text(234, 160, "CPU主存", 14)
    box(234, 183, 169, 69, "#f7fafc")
    text(245, 202, "文件缓存 /dev/shm", 11)
    text(245, 232, "文件形式，也在内存")
    box(464, 183, 280, 69, "#f7fafc")
    text(476, 202, "PS存储进程：权重张量", 12)
    for i in range(6):
        box(478 + i * 29, 222, 23, 20, "#6d92b9")
    arrow((165, 163), (233, 211))
    text(170, 221, "缓存", 11)
    arrow((404, 220), (463, 220))
    text(433, 199, "读入", 11, ha="center")
    text(234, 279, "PS管理进程也在本机：管理版本和协调传输，不代替GPU计算。", 11)
    arrow((520, 302), (285, 357))
    arrow((603, 302), (454, 357))
    text(285, 329, "初次拉取权重", 11)
    groups = [(230, "训练GPU ×2", "#bed3e7", 2), (405, "推理GPU ×3", "#d4c8e6", 3), (588, "环境GPU ×3", "#c3dece", 3)]
    for x, label, color, count in groups:
        text(x, 372, label, 12)
        width = 65 if count == 2 else 47
        for index in range(count):
            bx = x + index * (width + 7)
            box(bx, 393, width, 49, color)
            text(bx + width / 2, 417, "V0" if x < 580 else "工具", 12, ha="center")
    text(25, 244, "文件缓存并不等于", 11)
    text(25, 267, "PS的权重张量。", 11)
    text(25, 316, "图为数据位置示意，", 11)
    text(25, 339, "不表示内存占比。", 11)
    text(223, 456, "V0表示同一权重版本，训练GPU可以各自只持有所需分片。", 11)
    box(25, 486, 750, 68, "#e4eee8")
    text(40, 507, "训练更新后：训练GPU中的V1 → PS主存 → 推理GPU中的V1", 13)
    text(40, 535, "正常权重同步走内存传输，保存检查点到磁盘是另一项操作。", 12)
    target = Path(__file__).resolve().parents[2] / "experiments/ps-host-memory"
    for suffix in (".png", ".svg"):
        fig.savefig(target.with_suffix(suffix), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
