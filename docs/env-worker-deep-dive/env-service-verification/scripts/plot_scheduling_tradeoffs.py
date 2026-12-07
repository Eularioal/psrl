"""Plot phase differences for completed PSRL strategy pairs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS.parent.parent / "experiments"
CASES = (
    ("40 题组 · 3＋3 · 十步", "vision-pressure-g40-repeat-20261202/g40-10"),
    ("20 题组 · 4＋2 · 十步", "vision-pressure-g20-e4r2-repeat-20261202/g20-10"),
    ("40 题组 · 5＋1 · 两步", "vision-g40-e5r1-20261202/g40-2"),
    ("20 题组 · 0 GiB 注入 · 两步", "vision-memory-cleanup-20261202/g20-2"),
)
COLORS = ("#6798C9", "#168275", "#E39445")


def paired_phases(path):
    arms = json.loads((RESULTS / path / "comparison.json").read_text())["arms"]
    command, full = (arms[key] for key in ("command_static", "command_elastic"))
    if not all(arm["complete_workload"] for arm in (command, full)) or command["work"] != full["work"]:
        raise ValueError(f"Comparison has unequal completed work: {path!r}.")
    initialization = full["initialization_s"] - command["initialization_s"]
    training = full["training_s"] - command["training_s"]
    total = full["launch_to_cleanup_s"] - command["launch_to_cleanup_s"]
    return (initialization, training, total - initialization - training), total


def main():
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    plt.rcParams.update({"font.size": 14, "axes.unicode_minus": False, "svg.fonttype": "path"})
    figure, ax = plt.subplots(figsize=(8, 4.35), dpi=100)
    figure.subplots_adjust(left=0.34, right=0.83, top=0.71, bottom=0.29)
    figure.text(0.03, 0.92, "完整方案在哪些场景省时间", fontproperties=font, fontsize=20, color="#193852")
    figure.text(0.03, 0.84, "对照 Command 静态 · 启动至清理 · 每行独立配对", fontproperties=font, color="#37536B")
    for i, (label, color) in enumerate(zip(("初始化", "训练", "其余与清理"), COLORS, strict=True)):
        x = 0.035 + i * 0.205
        figure.text(x, 0.115, "■", color=color, fontsize=15)
        figure.text(x + 0.027, 0.115, label, fontproperties=font)
    figure.text(0.03, 0.045, "3＋3 等为环境卡＋推理卡，另有 2 张训练卡", fontproperties=font, color="#37536B")
    for row, (_, path) in enumerate(CASES):
        values, total = paired_phases(path)
        negative = positive = 0.0
        for value, color in zip(values, COLORS, strict=True):
            ax.barh(row, value, left=negative if value < 0 else positive, height=0.53, color=color)
            negative += min(0, value)
            positive += max(0, value)
        ax.plot(total, row, marker="D", markersize=5, color="#193852")
        ax.text(
            1.04,
            row,
            f"{total:+.1f} 秒",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontproperties=font,
        )
    ax.text(1.04, 1.04, "◆ 总差", transform=ax.transAxes, fontproperties=font, color="#193852")
    ax.set_yticks(range(len(CASES)), [label for label, _ in CASES], fontproperties=font)
    ax.invert_yaxis()
    ax.set_xlim(-830, 310)
    ax.set_xticks([-800, -600, -400, -200, 0, 200])
    ax.set_xlabel("完整方案减 Command 静态（秒）", fontproperties=font, labelpad=2)
    ax.axvline(0, color="#33485B", linewidth=1)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for extension in ("png", "svg"):
        figure.savefig(OUTPUT / f"scheduling-tradeoffs.{extension}", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
