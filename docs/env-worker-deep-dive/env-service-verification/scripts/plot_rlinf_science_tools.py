"""Plot the measured setup, CUDA tool batch, and teardown times."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch


def plot_comparison(comparison: Path, output: Path, font: Path) -> None:
    arms = json.loads(comparison.read_text())["arms"]
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "svg.fonttype": "path",
        "text.color": "#182536",
        "axes.labelcolor": "#182536",
        "xtick.color": "#43536a",
        "ytick.color": "#182536",
    })
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=100, facecolor="white")
    fig.subplots_adjust(left=0.18, right=0.95, top=0.69, bottom=0.35)
    fig.text(0.06, 0.92, "同一批 Science 工具命令的实机耗时", fontsize=18, weight="bold")
    fig.text(0.06, 0.84, "两张 H20，每卡并发一条，4 条小模型训练命令加 4 条评分命令", fontsize=12)
    colors = {"setup": "#dd9c51", "batch": "#307b93", "teardown": "#94a3b8"}
    order = ("psrl", "rlinf")
    labels = ("PSRL Command", "RLinf ToolWorker")
    for position, arm in enumerate(order):
        row = arms[arm]
        setup, batch, total = (row[key] for key in ("setup_s", "batch_s", "arm_s"))
        teardown = total - setup - batch
        ax.barh(position, setup, height=0.44, color=colors["setup"])
        ax.barh(position, batch, left=setup, height=0.44, color=colors["batch"])
        ax.barh(position, teardown, left=setup + batch, height=0.44, color=colors["teardown"])
        ax.text(setup * 0.5, position, f"{setup:.2f}", ha="center", va="center", fontsize=10)
        ax.text(setup + batch * 0.5, position, f"{batch:.2f}", color="white",
                ha="center", va="center", fontsize=12, weight="bold")
        ax.text(total + 0.9, position, f"{total:.2f}", va="center", fontsize=11)
    ax.set_yticks(range(len(order)), labels)
    ax.set_xlim(0, 76)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xticks(range(0, 71, 10))
    ax.invert_yaxis()
    ax.tick_params(axis="both", length=0, labelsize=11)
    ax.set_xlabel("每组经过时间（秒）", fontsize=11, labelpad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e7edf3")
    ax.spines[:].set_visible(False)
    handles = [Patch(facecolor=color, label=label) for color, label in zip(
        colors.values(), ("工具初始化", "整批 CUDA 命令", "关闭"),
    )]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.053, 0.106),
               frameon=False, ncol=3, fontsize=11)
    fig.text(0.06, 0.04, "单次配对，共用已启动的 Ray。任务由脚本驱动，计时覆盖环境工具阶段。", fontsize=10)
    fig.savefig(output.with_suffix(".png"))
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path,
                        default=Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf"))
    args = parser.parse_args()
    plot_comparison(args.comparison, args.output, args.font)
