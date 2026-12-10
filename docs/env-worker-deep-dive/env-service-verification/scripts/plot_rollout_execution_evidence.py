"""Draw why transition completions require evidence but cannot fit stable throughput."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def main(output):
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 7))
    ax.axis("off")

    def text(x, y, value, size=12, color="#24384e"):
        ax.text(x, y, value, fontproperties=font, fontsize=size, color=color)

    text(.15, 6.6, "执行过的请求，都应留下证据", 17)
    text(.15, 6.08, "教学时间线：A 在原环境卡 GPU 4 上生成，途中发生分卡变化。", 12)
    text(.15, 5.4, "请求 A", 12)
    ax.add_patch(Rectangle((1.65, 5.22), 5.0, .42, color="#397eb4"))
    text(2, 5.32, "实际生成：t=1 至 t=5", 12, "white")
    text(.15, 4.65, "调卡", 12)
    ax.add_patch(Rectangle((4.15, 4.47), 3.75, .42, color="#cc8839"))
    text(4.35, 4.57, "t=3 至 t=6", 12, "white")
    ax.plot([6.65, 6.65], [4.25, 5.85], linestyle="--", color="#24384e")
    text(7, 5.35, "t=5：请求完成", 11)
    text(.15, 3.85, "完成时仍在调卡：计算发生了，但无法归入一种稳定资源配置。", 12)
    ax.plot([.15, 9.8], [3.5, 3.5], color="#cbd7e2")
    text(.15, 3.03, "旧记录逻辑", 13, "#a43c44")
    text(2.35, 3.03, "过滤整个完成事件 → 验收看不到 GPU 4 的工作", 12)
    text(.15, 2.4, "修复后", 13, "#16735c")
    ax.add_patch(Rectangle((2.3, 1.74), 7.15, .65, color="#d9eee5"))
    text(2.5, 1.96, "执行记录：保留 GPU、请求身份、起止时间和分配版本", 11.5)
    ax.add_patch(Rectangle((2.3, .84), 7.15, .65, color="#f6e6c8"))
    text(2.5, 1.06, "吞吐样本：继续排除此请求，避免拟合混合配置", 11.5)
    text(.15, .22, "同一请求，两种用途。验收仍要求真实工作；教学时间不代表实测时长。", 10.5)
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.02)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"rollout-execution-evidence.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
