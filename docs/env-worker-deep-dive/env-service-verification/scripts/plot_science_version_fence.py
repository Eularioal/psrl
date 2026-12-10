"""Explain the observed version reopening race and its admission fence."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main():
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=100)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    fig.subplots_adjust(left=.02, right=.98, top=.98, bottom=.02)

    def text(x, y, value, size=12, color="#243746"):
        ax.text(x, y, value, fontproperties=FONT, fontsize=size, color=color, va="center")

    def box(x, y, content, color):
        ax.add_patch(FancyBboxPatch((x, y), 28, 15, boxstyle="round,pad=0.5", fc=color, ec="#999"))
        text(x + 1.5, y + 7.5, content, 12)

    text(2, 95, "先关闭旧版本，再等待 GPU 归还", 18)
    text(2, 87, "场景：第 4 步已收齐，正在归还借卡，随后同步第 5 版权重。", 12)
    text(2, 77, "旧顺序：关闭标记写得晚，控制器可能重新打开第 4 版", 13, "#a4403d")
    for x, value, color in [(3, "生成入口关闭\nclosed 仍为 3", "#f5dbb7"),
                             (36, "等待归还时读到\nV4：ready=true", "#d3e5f5"),
                             (69, "4 > 3，被当成新版\nV4 再次获准进入", "#f3c9c6")]:
        box(x, 55, value, color)
    for x in (32, 65):
        ax.annotate("", xy=(x + 3, 62), xytext=(x, 62), arrowprops={"arrowstyle": "->"})
    text(3, 47, "实测：第 4 版屏障之后，控制日志仍出现 V4 的新生成负载，随后版本检查报错。", 11)
    text(2, 37, "新顺序：先写 closed=4，再做可能耗时的归还", 13, "#357452")
    for x, value, color in [(3, "入口关闭\n立即写 closed=4", "#c7e7d3"),
                             (36, "仍读到旧快照 V4\n4 ≤ 4，继续等待", "#d3e5f5"),
                             (69, "两副本均就绪 V5\n5 > 4，允许生成", "#c7e7d3")]:
        box(x, 15, value, color)
    for x in (32, 65):
        ax.annotate("", xy=(x + 3, 22), xytext=(x, 22), arrowprops={"arrowstyle": "->"})
    text(3, 6, "每条生成还携带 expected_version，引擎在执行前核对；CPU 旧／新竞态回归已通过。", 11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-version-fence.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
