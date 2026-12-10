"""Explain portable tool ownership and pooled episode reservations with teaching timelines."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")


def main():
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.patch.set_facecolor("#f7f9fd")
    ax.set(xlim=(0, 8), ylim=(0, 5.8))
    ax.axis("off")

    def text(x, y, value, size=11):
        ax.text(x, y, value, fontproperties=FONT, fontsize=size, color="#23364d")

    def bar(x, y, w, color, label):
        ax.add_patch(Rectangle((x, y), w, .36, facecolor=color, edgecolor="white"))
        text(x + .08, y + .10, label, 10)

    text(.15, 5.45, "同一条轨迹 A：工具继续执行，生成卡可以先归还", 15)
    text(.15, 5.08, "教学假设：GPU4 上的工具执行 20 秒，第 5 秒要求回收生成卡。")
    for value in (0, 5, 10, 15, 20):
        x = 1.65 + value * .29
        text(x, 4.70, str(value) + "秒", 10)
        ax.plot([x, x], [2.65, 4.55], color="#d9e1ed", lw=.7, zorder=0)
    text(.15, 4.17, "环境 GPU4")
    bar(1.65, 4.05, 5.8, "#ffc88b", "同一命令持续运行：请求 A/train，只执行一次")
    text(.15, 3.60, "旧适配")
    bar(1.65, 3.48, 1.45, "#9dcbed", "生成卡驻留")
    bar(3.10, 3.48, 4.35, "#f3b2ad", "等待工具结果，生成卡还不能交出")
    text(.15, 3.03, "新适配")
    bar(1.65, 2.91, 1.45, "#9dcbed", "生成卡驻留")
    bar(3.10, 2.91, 4.35, "#a8d9ba", "迁移请求编号；生成卡交回作者调度器")
    text(.15, 2.48, "20秒：新 worker 取回原结果；迁移不重新执行训练命令。", 11)
    text(.15, 1.98, "Episode 也能复用容器，同时保留整轨迹持卡", 13)
    text(.15, 1.55, "GPU预算")
    bar(1.65, 1.43, 1.5, "#ffc88b", "训练命令")
    bar(3.15, 1.43, 1.7, "#cbb7e8", "模型回复期间保留")
    bar(4.85, 1.43, 1.2, "#ffc88b", "检查命令")
    bar(6.05, 1.43, 1.4, "#cbb7e8", "最终回复后归还")
    text(.15, 1.00, "CPU/容器")
    bar(1.65, .88, 5.8, "#afc9e3", "轨迹 A 使用到最终回复；归还 GPU 后重置容器，供 B 复用")
    text(.15, .42, "上下两段时间线分别示意；下段条宽不表示实测耗时。", 10.5)
    text(.15, .12, "代码及三组真实 GPU 先导已通过；正式五组速度对照在后台执行。", 10.5)
    fig.subplots_adjust(left=.01, right=.995, top=.995, bottom=.01)
    root = Path(__file__).resolve().parents[3] / "_static/img"
    for suffix in ("png", "svg"):
        fig.savefig(root / f"science-portable-tools.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
