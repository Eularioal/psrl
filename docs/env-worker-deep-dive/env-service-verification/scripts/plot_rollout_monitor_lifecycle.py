"""Draw the shutdown ordering fixed by the final rollout monitoring handshake."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.3), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 8))
    ax.axis("off")

    def label(x, y, value, size=12, color="#24384e", **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, color=color, **kwargs)

    def bar(y, start, end, color):
        ax.broken_barh([(start, end - start)], (y - .24, .48), facecolors=color)

    label(.1, 7.65, "任务完成之后，谁先停止？", 17)
    label(.1, 7.15, "示意图：从左向右读，横向间距不代表实测时长。", 11)
    label(.1, 6.55, "旧顺序：vLLM 已关闭，控制器仍发起下一次查询", 13)
    label(.1, 5.82, "vLLM 服务")
    bar(5.95, 2, 6.0, "#5b9bd5")
    bar(5.95, 6, 9.6, "#cdd4dc")
    label(3.2, 5.87, "接收连接", color="white")
    label(6.7, 5.87, "已关闭")
    label(.1, 4.98, "状态查询")
    for x in (2.7, 4.4):
        ax.scatter(x, 5.1, s=100, color="#298677")
    ax.scatter(7.3, 5.1, s=130, marker="x", color="#bb3b45", linewidths=3)
    label(5.8, 4.43, "新连接被拒绝 → 记录 error", 12, "#a22e3e")
    ax.plot([.1, 9.7], [4.05, 4.05], color="#cbd5df")
    label(.1, 3.55, "新顺序：先停止监控，再确认最终完成，最后关闭", 13)
    label(.1, 2.78, "vLLM 服务")
    bar(2.9, 2, 8, "#5b9bd5")
    bar(2.9, 8, 9.6, "#cdd4dc")
    label(3.0, 2.82, "等待监控结束期间仍可响应", 11, "white")
    label(.1, 1.93, "状态查询")
    bar(2.05, 3.5, 5.2, "#298677")
    label(3.65, 1.97, "当前查询", 11, "white")
    ax.plot([5.5, 5.5], [1.55, 3.2], color="#a47113", linestyle="--")
    label(5.65, 1.95, "停止后续查询", 11)
    label(4.8, 1.17, "最终完成确认", 11)
    label(8.02, 2.82, "关闭", 11)
    label(.1, .35, "保护边界：运行中断连仍然失败；最终确认前等待在途查询。", 12)
    fig.subplots_adjust(left=.025, right=.99, top=.99, bottom=.02)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"rollout-monitor-lifecycle.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[3] / "_static/img")
    main(parser.parse_args().output)
