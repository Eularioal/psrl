"""Plot observed wall-clock phases of the real two-replica migration probe."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main(root):
    result = json.loads((root / "comparison.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 5.1), dpi=100)
    fig.subplots_adjust(left=.15, right=.95, top=.70, bottom=.32)
    for y, row in zip((1, 0), result["arms"]):
        begin = row["started_at"]
        release = row["released_at"] - begin
        tool_end = row["tool"]["finished_at"] - begin
        finish = row["finished_at"] - begin
        ax.barh(y, release, color="#83b3dd", height=.42)
        ax.barh(y, tool_end - release, left=release, color="#83c3a1", height=.42)
        ax.barh(y, finish - tool_end, left=tool_end, color="#c5bbd8", height=.42)
        ax.text((release + tool_end) / 2, y, "视觉工具", ha="center", va="center",
                fontproperties=FONT, fontsize=12)
        if y:
            ax.text(release / 2, y, "等待长生成结束", ha="center", va="center", fontproperties=FONT, fontsize=12)
        else:
            ax.text((tool_end + finish) / 2, y, "等续接＋恢复", ha="center", va="center",
                    fontproperties=FONT, fontsize=11)
        ax.text(finish + .4, y, f"{finish:.2f} 秒", va="center", fontproperties=FONT, fontsize=12)
        ax.annotate(f"腾卡 {release:.2f} 秒", xy=(release, y + .22), xytext=(release + 1, y + .43),
                    arrowprops={"arrowstyle": "->", "color": "#555"}, fontproperties=FONT, fontsize=11)
    ax.set_yticks([1, 0], ["自然排空", "迁移续接"], fontproperties=FONT, fontsize=13)
    ax.set_xlim(0, 45)
    ax.set_ylim(-.45, 1.75)
    ax.set_xlabel("同一长请求开始后的时间／秒", fontproperties=FONT, fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=c, label=s) for c, s in [
        ("#83b3dd", "生成／腾卡"), ("#83c3a1", "工具启动与执行"), ("#c5bbd8", "等待与模型恢复")]],
        loc="upper left", bbox_to_anchor=(-.1, 1.24), prop=FONT, ncol=3, frameon=False)
    fig.text(.04, .95, "迁走长生成，让环境工作与剩余生成重叠", fontproperties=FONT, fontsize=17)
    fig.text(.04, .88, "实测：2 个 H20 上的 1.5B 副本；各组 3072 token＋CIFAR 训练、评分；零策略步。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .82, "副本预热后计时，结束包含工具、长生成与原副本恢复；两组各测一次。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .20, "迁移组在约第 1 秒保留前 128 token，GPU1 续接；GPU0 腾出后执行工具。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .13, "环境等待 24.13 → 0.31 秒；整组 39.02 → 24.15 秒，减少 38.12%。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .06, "两组 token 序列相同、评分同为 0.25；固定长生成机制验证，正式训练收益另测。",
             fontproperties=FONT, fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-migration-result.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
