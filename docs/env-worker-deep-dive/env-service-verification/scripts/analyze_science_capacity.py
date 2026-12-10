"""Fit a bounded batch model and audit its transfer to the complete training run."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def analyze(root):
    points = json.loads((root / "calibration/points.json").read_text())
    samples = {n: [p["work_s"] for p in points if p["cap"] == n] for n in (1, 2, 4)}
    times = {n: median(v) for n, v in samples.items()}
    a = (times[1] - times[4]) / (1 - 1 / 4)
    b = times[1] - a
    prediction = a / 2 + b
    phases = {}
    for n in samples:
        rows = []
        for p in points:
            if p["cap"] == n:
                path = root / f"calibration/point-{p['index']}-cap{n}/commands.json"
                rows.extend(c for t in json.loads(path.read_text()) for c in t["commands"])
        phases[n] = {
            key: mean(c["result"][key] for c in rows)
            for key in ("preparation_s", "compute_s", "task_wall_s")
        }
        phases[n]["gpu_holding_s"] = mean(
            c["admission"]["released_at"] - c["admission"]["admitted_at"] for c in rows
        )
    arms = json.loads((root / "common-comparison.json").read_text())["arms"]
    base, tuned = arms["env_full_cap2"], arms["env_full"]
    delta = {
        key: tuned[key] - base[key]
        for key in ("group_entry_to_cleanup_s", "entry_to_first_policy_step_end_s",
                    "first_to_last_policy_step_end_s", "last_policy_step_end_to_cleanup_s")
    }
    calibration = json.loads((root / "calibration/status.json").read_text())["total_s"]
    saved = -delta["group_entry_to_cleanup_s"]
    result = {
        "scope": "Post-hoc descriptive CPU analysis of completed GPU measurements.",
        "source": root.name,
        "batch": {"trajectories": 4, "gpu_commands": 8, "llm_requests": 0},
        "samples_s": samples,
        "median_batch_s": times,
        "phase_mean_s": phases,
        "model": {
            "formula": "T8(n) = A/n + B",
            "A_s": a, "B_s": b, "fit_caps": [1, 4], "held_out_cap": 2,
            "held_out_prediction_s": prediction,
            "held_out_observed_s": times[2],
            "held_out_absolute_percentage_error": abs(prediction / times[2] - 1) * 100,
            "validated_caps": [1, 2, 4],
            "extrapolation": False,
            "limitations": "Three distinct caps, one or two samples each. Four ready chains only. "
                           "No saturation point identified. Setup excluded from the fitted batch time.",
        },
        "single_gpu_cap2_to_cap4_saved_pct": (1 - times[4] / times[2]) * 100,
        "pipeline_delta_cap4_minus_cap2_s": delta,
        "calibration_total_s": calibration,
        "calibration_break_even_jobs": None if saved <= 0 else int(np.ceil(calibration / saved)),
        "break_even_scope": "Identical complete two-step jobs including startup and cleanup.",
        "slot_bound": {"formula": "min(H, G*n, D)", "H": 16, "G": 4,
                       "cap2_without_borrow": 8, "cap2_with_one_borrow": 10,
                       "cap4_without_borrow": 16, "cap4_with_one_borrow": 16,
                       "assumption": "D >= 16 ready commands. This is a bound, not measured occupancy."},
    }
    (root / "capacity-model.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result, arms


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}")
    plt.close(fig)


def plot_model(data):
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.12, right=.96, top=.74, bottom=.34)
    style(ax)
    a, b = data["model"]["A_s"], data["model"]["B_s"]
    n = np.linspace(1, 4, 100)
    ax.plot(n, a / n + b, "--", color="#387ba0", label="两点拟合的描述曲线")
    for cap, values in data["samples_s"].items():
        ax.scatter([cap] * len(values), values, s=60, color="#32896b", zorder=3)
        ax.annotate(f"{median(values):.2f} 秒", (cap, median(values)),
                    xytext=(10, 8) if cap < 4 else (-76, 15), textcoords="offset points",
                    fontproperties=FONT, fontsize=12)
    ax.scatter([2], [a / 2 + b], marker="x", s=100, color="#d37d31", zorder=4)
    ax.set_xticks([1, 2, 4])
    ax.set_ylim(12, 72)
    ax.set_xlabel("每卡命令并发上限 n", fontproperties=FONT, fontsize=13)
    ax.set_ylabel("固定批次完成时间／秒", fontproperties=FONT, fontsize=13)
    ax.legend(prop=FONT, frameon=False, loc="upper right")
    fig.text(.04, .94, "单卡短测：并发增加，少排几轮的收益更大", fontproperties=FONT, fontsize=17)
    fig.text(.04, .88, "实测：1 张 H20，4 条固定轨迹，各含训练＋评分，共 8 条 GPU 命令。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .82, "CIFAR-10／COCO 各半，容器已准备好，批次内含导入、计算及 GPU 归还。",
             fontproperties=FONT, fontsize=11)
    fig.text(.04, .19, f"用并发 1、4 拟合：T8(n) = {a:.2f}/n + {b:.2f} 秒。",
             fontproperties=FONT, fontsize=13)
    fig.text(.04, .12, f"留出并发 2：预测 {a / 2 + b:.2f} 秒，实测 34.86 秒，误差 0.62%。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .05, "虚线为描述模型。重复次数有限，已测范围 1／2／4，性能饱和点仍待确定。",
             fontproperties=FONT, fontsize=11)
    save(fig, "science-capacity-model")


def plot_pipeline(arms):
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.20, right=.96, top=.74, bottom=.35)
    style(ax)
    keys = ["env_full_cap2", "env_full", "command_static", "episode_static"]
    ax.set_yticks(range(4), ["完整／并发 2", "完整／并发 4", "Command／4", "Episode／4"],
                  fontproperties=FONT, fontsize=12)
    left = np.zeros(4)
    fields = [("entry_to_first_policy_step_end_s", "启动＋首步", "#8cb9d6"),
              ("first_to_last_policy_step_end_s", "第二步", "#75b99c"),
              ("last_policy_step_end_to_cleanup_s", "清理", "#e7b46d")]
    for field, label, color in fields:
        values = [arms[k][field] for k in keys]
        ax.barh(range(4), values, left=left, color=color, height=.58, label=label)
        left += values
    for i, value in enumerate(left):
        ax.text(value + 2, i, f"{value:.2f}", va="center", fontsize=12)
    ax.set_xlim(0, 340)
    ax.invert_yaxis()
    ax.set_xlabel("同组入口到物理清理／秒", fontproperties=FONT, fontsize=12)
    ax.legend(prop=FONT, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-.18, 1.02))
    fig.text(.04, .94, "接回训练：单卡变快，整组仍需看其他约束", fontproperties=FONT, fontsize=17)
    fig.text(.04, .87, "实测：8 张 H20，1.5B，2 策略步／64 轨迹／128 命令，每组一次。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .22, "完整 2→4：第二步少 6.86 秒，启动＋首步多 8.54 秒，清理多 1.14 秒。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .14, "16 个容器的理论上界：4 卡×4 条＝16，增加第 5 卡仍最多 16 条。",
             fontproperties=FONT, fontsize=12)
    fig.text(.04, .06, "完整／4 借卡 2 次，128 条命令均在独立卡上执行。借卡增量收益待改善。",
             fontproperties=FONT, fontsize=11)
    save(fig, "science-capacity-pipeline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result, rows = analyze(parser.parse_args().root)
    plot_model(result)
    plot_pipeline(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
