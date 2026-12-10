"""Draw the measured small batch protocol failure and its CPU validated correction."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def main(output):
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 7.7))
    ax.axis("off")

    def text(x, y, content, size=12, color="#24384e", **kwargs):
        ax.text(x, y, content, fontproperties=font, fontsize=size, color=color, **kwargs)

    def cells(x, y, color):
        for i in range(2):
            ax.add_patch(Rectangle((x + .43 * i, y), .38, .38, color=color))

    text(.15, 7.2, "缩小实验时，要一起检查接收额度", 17)
    text(.15, 6.65, "本次实际协议：4 个题组，每组 2 条轨迹，共 8 条序列。", 12)
    colors = ["#407bb4", "#b6782e", "#8571b3", "#26918d"]
    for i, color in enumerate(colors):
        x = 1.45 + i * 2.05
        text(x, 6.08, f"题组 {i + 1}", 12)
        cells(x, 5.4, color)
    text(.15, 4.87, "每个彩色方块是一条序列；同题两条序列打成一包发送。", 11)
    ax.plot([.15, 9.8], [4.55, 4.55], color="#ccd6e0")
    text(.15, 4.08, "失败配置：8 个奖励进程，每个只预留 1 条序列", 13, "#a52d3b")
    cells(1.45, 3.25, colors[0])
    ax.add_patch(Rectangle((1.4, 3.2), .48, .48, fill=False, edgecolor="#ad3242", linewidth=2))
    ax.annotate("", xy=(2.06, 3.85), xytext=(2.06, 3.65), arrowprops={"arrowstyle": "->", "color": "#ad3242"})
    text(2.75, 3.36, "8 ÷ 8 = 1，但第一包有 2 条 → 触发断言", 12)
    text(.15, 2.6, "修复配置：4 个奖励进程，每个接收一个完整题组", 13, "#16735c")
    for i, color in enumerate(colors):
        x = 1.45 + i * 2.05
        ax.add_patch(Rectangle((x - .07, 1.68), .95, .56, facecolor="#e3f2eb", edgecolor="#269579", linewidth=1.5))
        cells(x, 1.77, color)
        text(x - .13, 1.22, f"奖励进程 {i + 1}", 11)
    text(.15, .65, "8 ÷ 4 = 2，每包刚好容纳；题组数与 GPU 调度保持原样。", 12)
    text(.15, .12, "旧配置已实机失败，新配置已通过 CPU 接收回归；完整链路另行验收。", 10.5)
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.02)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"experiment-batch-contract.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
