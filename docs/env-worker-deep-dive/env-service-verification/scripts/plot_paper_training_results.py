"""Plot the completed current-version PSRL training comparisons."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch


VERIFICATION = Path(__file__).resolve().parents[1]
RESULTS = VERIFICATION / "results"
EXPERIMENTS = VERIFICATION.parent / "experiments"
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
POLICIES = (
    ("episode_static", "Episode 静态"),
    ("command_static", "Command 静态"),
    ("command_elastic", "完整方案"),
)
CASES = (
    ("视觉复测 · 20 题组", "current-training-replay-vision-20261203/g20-2"),
    ("普通 AIME 复测 · 10 题组", "current-training-replay-aime-20261203-v2/aime-2"),
    ("视觉容量对照 · 每卡 16 GiB", "vision-init-light-training-148-20261203/g20-2"),
    ("视觉容量对照 · 每卡 90 GiB", "vision-init-exact90-local-20261203/g20-2"),
)
PHASES = (("初始化", "#85A9DC"), ("训练", "#157E75"), ("其余与清理", "#DE9A43"))


def main():
    figure, axes = plt.subplots(len(CASES), figsize=(8, 7), dpi=100, sharex=True)
    figure.subplots_adjust(left=0.21, right=0.93, top=0.88, bottom=0.11, hspace=0.65)
    figure.text(0.035, 0.945, "启动优化后完成两步训练的用时", fontproperties=FONT, fontsize=18)
    for axis, (label, case) in zip(axes, CASES, strict=True):
        evidence = json.loads((RESULTS / case / "comparison.json").read_text(encoding="utf-8"))
        arms = [evidence["arms"][key] for key, _ in POLICIES]
        if not all(arm["complete_workload"] and arm["work"] == arms[0]["work"] for arm in arms):
            raise ValueError(f"Comparison has incomplete or unequal work: {case}.")
        axis.set_title(label, loc="left", fontproperties=FONT, fontsize=13)
        for row, arm in enumerate(arms):
            initialization = arm["initialization_s"]
            training = arm["training_s"]
            total = arm["launch_to_cleanup_s"]
            starts = (0, initialization, initialization + training)
            lengths = (initialization, training, total - initialization - training)
            for start, length, (_, color) in zip(starts, lengths, PHASES, strict=True):
                axis.barh(row, length, left=start, height=0.63, color=color)
            axis.text(total + 14, row, f"{total:.1f}", va="center", fontsize=11)
        axis.set_yticks([0, 1, 2], [label for _, label in POLICIES], fontproperties=FONT, fontsize=11)
        axis.set_xlim(0, 1140)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(length=0)
    axes[-1].set_xlabel("启动至物理清理的时间（秒）", fontproperties=FONT, fontsize=11)
    handles = [Patch(facecolor=color, label=label) for label, color in PHASES]
    figure.legend(handles=handles, ncol=3, frameon=False, loc="lower center", prop=FONT)
    for extension in ("png", "svg"):
        figure.savefig(EXPERIMENTS / f"paper-training-results.{extension}", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
