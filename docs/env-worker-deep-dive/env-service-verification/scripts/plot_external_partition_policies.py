"""Plot the makespan and summed GPU waits from the paired CPU replay."""

import argparse
import json
from pathlib import Path

METHODS = {
    "command_static": ("Command 静态", "#8293A9"),
    "sharing_only": ("仅共享", "#98B3CF"),
    "full": ("完整方案", "#067669"),
    "rlinf_request_count": ("RLinf 请求数", "#5546A8"),
    "firepool_quota": ("Firepool 配额", "#AC4B23"),
}


def plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    chinese = font_manager.FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    labels, colors = zip(*METHODS.values(), strict=True)
    names = range(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), height_ratios=(1, 1))
    fig.patch.set_facecolor("#F7F9FB")
    fig.text(0.07, 0.94, "借卡减少排队，能让最后一条轨迹更早完成吗", fontproperties=chinese, fontsize=19)
    fig.text(0.07, 0.88, "实测 Science 轨迹的 CPU 回放，每条轨迹含两条 GPU 命令和三个模型请求",
             color="#445566", fontproperties=chinese, fontsize=11)
    studies = [row for row in report["studies"] if row["scenario"]["shared_slowdown"] == 1.25]
    for column, (study, title) in enumerate(zip(studies, ("视觉 · 80 条轨迹", "高压力 · 160 条轨迹"), strict=True)):
        for row, (metric, x_label, bound) in enumerate((
            ("batch_s", "收齐轨迹并清理（秒）", 850),
            ("total_gpu_wait_s", "所有命令的 GPU 等待之和（秒）", 5600),
        )):
            ax = axes[row, column]
            ax.set_facecolor("#F7F9FB")
            values = [study["strategies"][name][metric] for name in METHODS]
            ax.barh(names, values, color=colors, height=0.62, zorder=3)
            ax.set_xlim(0, 400 if row == 0 and column == 0 else bound)
            ax.set_yticks(names, labels if column == 0 else [""] * len(labels), fontproperties=chinese, fontsize=11)
            ax.invert_yaxis()
            ax.set_xlabel(x_label, fontproperties=chinese, fontsize=11, labelpad=5)
            ax.tick_params(axis="both", length=0, labelsize=10)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color="#D9E2EA", linewidth=0.8)
            ax.set_axisbelow(True)
            for line, value in enumerate(values):
                ax.annotate(f"{value:,}", (value, line), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=10, color="#263243")
        axes[0, column].set_title(title, fontproperties=chinese, fontsize=14, loc="left", pad=10)
    tail = studies[1]["strategies"]["full"]["last_trajectory"]
    fig.text(
        0.07, 0.030,
        f"高压力末尾轨迹固定了约 {tail['preparation_s']:.0f} 秒命令前间隔（含原会话排队）。",
        color="#445566", fontproperties=chinese, fontsize=11,
    )
    fig.subplots_adjust(left=0.185, right=0.94, bottom=0.145, top=0.79, wspace=0.27, hspace=0.58)
    plt.rcParams["svg.fonttype"] = "path"
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--history-peak", action="store_true")
    args = parser.parse_args()
    if args.history_peak:
        METHODS = {
            "full": ("原借卡规则", "#8293A9"),
            "history_peak": ("历史峰值", "#067669"),
            "rlinf_request_count": ("请求数适配", "#5546A8"),
        }
    plot(json.loads(args.report.read_text()), args.figure)
