"""Plot measured job duration and command phases from the common TODO audit."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main(root):
    rows = json.loads((root / "todo-comparison.json").read_text())["arms"]
    keys = ["env_full_base", "env_full_warm", "env_full_prepared", "env_full"]
    labels = ["原完整", "＋容器预热", "＋CPU 分阶段", "＋按代价迁移"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.12, right=.97, top=.79, bottom=.23, hspace=.65)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(4), labels, fontproperties=FONT, fontsize=12)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].bar(range(4), [rows[k]["total_s"] for k in keys], width=.5, color="#7caed6")
    for i, key in enumerate(keys):
        axes[0].text(i, rows[key]["total_s"] + 5, f"{rows[key]['total_s']:.2f}", ha="center", fontsize=12)
    axes[0].set_ylim(0, 410)
    axes[0].set_ylabel("整组用时／秒", fontproperties=FONT, fontsize=12)
    for offset, field, color, label in [(-.18, "hold", "#80be9b", "GPU 持卡"),
                                        (.18, "import", "#e3ad67", "PyTorch 导入")]:
        values = [rows[k]["command_gpu_holding_mean_s"] if field == "hold"
                  else rows[k]["phase_means_s"]["torch_import"] for k in keys]
        axes[1].bar([i + offset for i in range(4)], values, width=.34, color=color, label=label)
        for i, value in enumerate(values):
            axes[1].text(i + offset, value + .25, f"{value:.2f}", ha="center", fontsize=11)
    axes[1].set_ylim(0, 17)
    axes[1].set_ylabel("单命令均值／秒", fontproperties=FONT, fontsize=12)
    axes[1].legend(prop=FONT, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.33))
    fig.text(.04, .95, "少占 GPU 名额，仍需验证整批是否更快", fontproperties=FONT, fontsize=17)
    fig.text(.04, .89, "实测：同一八卡 H20，1.5B，CIFAR-10＋COCO，每组 2 策略步／128 GPU 命令。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .84, "每组单次运行；总时间含启动、训练和清理。四组共享／整卡借卡均开启。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .15, "分阶段后：导入移到 GPU 准入前；导入并发峰值由 11 增至 16。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .095, "两种时长有重叠，柱高分别比较；CPU 竞争的因果贡献还需受控复测。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .04, "本轮真实生成迁移均为 0：最后一组的时间差保留运行路径与波动的解释范围。",
             fontproperties=FONT, fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-todo-results.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
