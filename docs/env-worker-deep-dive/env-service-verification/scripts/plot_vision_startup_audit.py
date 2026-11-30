"""Plot the measured startup stages of the November 30 vision comparison."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "env-service-verification/results/vision-network-fixed-20261129/startup-comparison-20261130.json"
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")


def main():
    data = json.loads(DATA.read_text())
    stages = ["ray", "imports", "config", "driver"]
    labels = ["启动 Ray", "worker 依赖导入", "配置预检", "主进程启动至首条轨迹"]
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for offset, arm, label, color in [
        (-0.18, "command_static", "Command 静态", "#427bb5"),
        (0.18, "command_elastic", "完整方案", "#df9240"),
    ]:
        bars = ax.barh(
            [i + offset for i in range(4)], [data[arm][key] for key in stages], height=0.34, label=label, color=color
        )
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=12)
    ax.set_yticks(range(4), labels, fontproperties=FONT, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 350)
    ax.set_xlabel("耗时（秒）", fontproperties=FONT, fontsize=13)
    ax.set_title("同节点十步视觉实验的初始化分段", fontproperties=FONT, fontsize=16)
    ax.legend(prop=FONT, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(BASE / "experiments/vision-startup-audit.png", dpi=100)
    fig.savefig(BASE / "experiments/vision-startup-audit.svg")


if __name__ == "__main__":
    main()
