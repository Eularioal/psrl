"""Plot completed paired runs directly from the common-backend audits."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

BASE = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parents[3] / "_static/img"
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
CASES = [
    ("纯语言", 2, "science-diversity-language-2-20261207-r1"),
    ("视觉＋语言", 2, "science-diversity-heterogeneous-2-20261207-r1"),
    ("纯语言", 10, "science-diversity-language-10-20261208-r2"),
    ("视觉＋语言", 10, "science-diversity-heterogeneous-10-20261208-r1"),
]
ARMS = [("rlinf_dynamic", "RLinf 原生调度", "#6b8db7"),
        ("episode_static", "Episode 静态", "#c4a46c"),
        ("command_static", "Command 静态", "#8c8fa7"),
        ("env_full", "完整 Env（三项关）", "#299e85")]


def main():
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.18, right=.84, bottom=.14, top=.77, hspace=.65)
    fig.text(.03, .96, "四组均完成：完整 Env 在两类任务、两个档位均更快", fontproperties=FONT, fontsize=16)
    summary = []
    for label, steps, name in CASES:
        data = json.loads((BASE / name / "common-comparison.json").read_text())
        assert data["status"] == "complete"
        arms = data["arms"]
        assert all(x["steps"] == steps and x["physical_release"] for x in arms.values())
        reference = arms["rlinf_dynamic"]["group_entry_to_cleanup_s"]
        ax = axes[0 if steps == 2 else 1]
        center = 0 if label == "纯语言" else 1.3
        for index, (key, title, color) in enumerate(ARMS):
            seconds = arms[key]["group_entry_to_cleanup_s"]
            y = center + (index - 1.5) * .2
            ratio = seconds / reference * 100
            ax.barh(y, ratio, height=.17, color=color, label=title if center == 0 else None)
            ax.text(ratio + 1, y, f"{seconds:,.0f} s", va="center", fontsize=10)
        full = arms["env_full"]["group_entry_to_cleanup_s"]
        summary.append({"case": name, "steps": steps, "label": label,
                        "total_s": {k: v["group_entry_to_cleanup_s"] for k, v in arms.items()},
                        "full_saves_percent": {k: (v["group_entry_to_cleanup_s"]-full)
                                               / v["group_entry_to_cleanup_s"]*100
                                               for k, v in arms.items() if k != "env_full"},
                        "first_to_last_policy_step_end_s": {
                            k: v["first_to_last_policy_step_end_s"] for k, v in arms.items()}})
    for ax, steps in zip(axes, [2, 10]):
        ax.set_yticks([0, 1.3], ["纯语言", "视觉＋语言"], fontproperties=FONT, fontsize=12)
        ax.invert_yaxis()
        ax.set_xlim(0, 130)
        ax.axvline(100, color="#999999", linestyle="--", linewidth=.8)
        ax.set_title(f"{steps} 策略步：各场景 RLinf 总时间＝100%", fontproperties=FONT, fontsize=12, loc="left")
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .925), ncol=2,
               prop=FONT, frameon=False)
    fig.text(.03, .055, "用时含每组启动与物理清理；每格同节点、同冻结版本、顺序单次测量。",
             fontproperties=FONT, fontsize=10)
    fig.text(.03, .018, "8 张 H20，1.5B 策略模型；数据来自对应 common-comparison.json；统计稳定性待复测。",
             fontproperties=FONT, fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-diversity-results.{suffix}")
    plt.close(fig)
    (BASE / "science-diversity-parallel-20261208-r1/completed-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
