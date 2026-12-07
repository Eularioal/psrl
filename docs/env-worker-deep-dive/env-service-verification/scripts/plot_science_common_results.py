"""Plot completed common-backend timings with an identical policy-step audit boundary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from plot_science_integration_failures import FONT, OUT


def main(root, output_stem="science-common-results"):
    protocol = json.loads((root / "protocol.json").read_text())
    steps = protocol["steps"]
    trajectories = protocol["expected"]["trajectories"]
    result = json.loads((root / "common-comparison.json").read_text())
    if result["status"] != "complete":
        raise ValueError("Four completed arms are required for the final comparison figure.")
    names = ["episode_static", "command_static", "env_full", "rlinf_dynamic"]
    labels = ["Episode 静态", "Command 静态", "完整 Env", "RLinf 原生动态"]
    rows = [result["arms"][name] for name in names]
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    fig.subplots_adjust(left=.23, right=.97, top=.8, bottom=.31)
    total = [r["group_entry_to_cleanup_s"] for r in rows]
    before = [r["entry_to_first_policy_step_end_s"] for r in rows]
    after = [r["first_policy_step_end_to_cleanup_s"] for r in rows]
    ax.barh(range(4), before, color="#86b9df", height=.6, label="入口至第 1 步完成")
    ax.barh(range(4), after, left=before, color="#8fcca2", height=.6, label="第 1 步完成至物理清理")
    for i, (head, tail, duration) in enumerate(zip(before, after, total, strict=True)):
        ax.text(head / 2, i, f"{head:.1f}", ha="center", va="center", fontsize=12)
        ax.text(head + tail / 2, i, f"{tail:.1f}", ha="center", va="center", fontsize=12)
        ax.text(duration + 4, i, f"{duration:.2f}", va="center", fontsize=12)
    ax.set_yticks(range(4), labels, fontproperties=FONT, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(total) * 1.18)
    ax.set_xlabel(f"本组入口起计时，秒；每组 {steps} 步、{trajectories} 条轨迹",
                  fontproperties=FONT, fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    fig.text(.04, .94, "共同底座四组：完整作业用时与统一训练边界", fontproperties=FONT, fontsize=17)
    fig.text(.04, .89, "同一 1.5B 模型、Megatron、Science 数据、八张 H20 和冻结源码", fontproperties=FONT, fontsize=11)
    ax.legend(prop=FONT, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False)
    fig.text(.04, .14, f"蓝色包含准备和第 1 步；绿色包含其后 {steps - 1} 步与清理。边界用同一训练回调。",
             fontproperties=FONT, fontsize=10)
    fig.text(.04, .095, "共同 Docker daemon 预备在各组计时之外；单次顺序测量，生成 token 数略有差异。",
             fontproperties=FONT, fontsize=10)
    fig.text(.04, .05, f"原始数据：{root.name}/common-comparison.json", fontproperties=FONT, fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{output_stem}.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-stem", default="science-common-results")
    args = parser.parse_args()
    main(args.root, args.output_stem)
