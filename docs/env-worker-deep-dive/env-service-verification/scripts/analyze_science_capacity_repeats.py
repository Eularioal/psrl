"""Audit completed capacity repeats and explain admission occupancy versus batch tails."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def analyze(root):
    status = json.loads((root / "calibration/status.json").read_text())
    if status["status"] != "complete" or not status["physical_release"]:
        raise ValueError(f"Completed, physically released scan required: {root}")
    points = json.loads((root / "calibration/points.json").read_text())
    if len(points) != 9 or any(p["status"] != "complete" or p["commands"] != 16 for p in points):
        raise ValueError("Expected nine completed points of sixteen commands each.")
    if any(p["rewards"] != points[0]["rewards"] for p in points):
        raise ValueError("Fixed-action scores differ across points.")
    measurements = []
    for point in points:
        trajectories = json.loads((root / f"calibration/point-{point['index']}-cap{point['cap']}"
                                   / "commands.json").read_text())
        commands = [c for t in trajectories for c in t["commands"]]
        holding = lambda c: c["admission"]["released_at"] - c["admission"]["admitted_at"]
        chains = [(t["benchmark"], sum(holding(c) for c in t["commands"])) for t in trajectories]
        total_holding = sum(holding(c) for c in commands)
        longest = max(chains, key=lambda row: row[1])
        benchmarks = {}
        for benchmark in sorted({t["benchmark"] for t in trajectories}):
            rows = [c for t in trajectories if t["benchmark"] == benchmark for c in t["commands"]]
            benchmarks[benchmark] = {
                **{key: mean(c["result"][key] for c in rows)
                   for key in ("preparation_s", "compute_s", "task_wall_s")},
                "holding_s": mean(holding(c) for c in rows),
            }
        measurements.append({**point,
                             "mean_holding_s": total_holding / len(commands),
                             "mean_admission_wait_s": mean(c["admission"]["admitted_at"]
                                                           - c["admission"]["requested_at"] for c in commands),
                             "admission_occupancy_mean": total_holding / point["work_s"],
                             "observed_work_bound_s": total_holding / point["cap"],
                             "observed_chain_bound_s": longest[1], "longest_service_chain": longest[0],
                             "by_benchmark": benchmarks})
    caps = {}
    for cap in (2, 4, 8):
        rows = [p for p in measurements if p["cap"] == cap]
        if len(rows) != 3 or any(p["peak_admitted_commands"] != cap for p in rows):
            raise ValueError("Each cap must have three runs and actually reach its declared concurrency.")
        caps[cap] = {"work_samples_s": [p["work_s"] for p in rows],
                     **{key: median(p[key] for p in rows) for key in (
                         "work_s", "setup_s", "total_s", "mean_holding_s", "mean_admission_wait_s",
                         "admission_occupancy_mean", "observed_work_bound_s", "observed_chain_bound_s")},
                     "by_benchmark": {b: {k: mean(p["by_benchmark"][b][k] for p in rows)
                                          for k in rows[0]["by_benchmark"][b]}
                                      for b in rows[0]["by_benchmark"]}}
    a = (caps[2]["work_s"] - caps[4]["work_s"]) / (.5 - .25)
    b = caps[2]["work_s"] - a / 2
    prediction = a / 8 + b
    result = {
        "root": root.name, "caps": caps, "points": measurements,
        "total_measurement_s": status["total_s"], "physical_release": True,
        "fixed_scores_equal": True, "policy_steps": 0, "commands": 144,
        "cap4_to_cap8_saved_percent": (1 - caps[8]["work_s"] / caps[4]["work_s"]) * 100,
        "round_cap4_to_cap8_saved_percent": [
            (1 - next(p["work_s"] for p in measurements if p["index"] // 3 == r and p["cap"] == 8)
             / next(p["work_s"] for p in measurements if p["index"] // 3 == r and p["cap"] == 4)) * 100
            for r in range(3)],
        "inverse_model": {"fit_caps": [2, 4], "held_out_cap": 8, "A_s": a, "B_s": b,
                          "prediction_s": prediction, "observed_s": caps[8]["work_s"],
                          "absolute_percentage_error": abs(prediction / caps[8]["work_s"] - 1) * 100},
        "scope": "Single H20, eight ready trajectories, two sequential commands each; three balanced rounds. "
                 "Identical precreated containers; batch excludes setup, total measurement includes it. "
                 "Holding-time bounds use observed durations, not predictive counterfactuals. "
                 "Admission occupancy is not SM utilization. Small local sample, no training speedup claim.",
    }
    (root / "capacity-repeat-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.10, right=.96, bottom=.37, top=.75, wspace=.27)
    fig.text(.03, .95, "同样十六条命令：提高并发后的收益与尾部", fontproperties=FONT, fontsize=17)
    fig.text(.03, .88, "1 张 H20；8 条轨迹各先训练再评分；2／4／8 并发各测三轮。",
             fontproperties=FONT, fontsize=12)
    for ax, data, label in zip(axes, results, ["纯语言", "视觉＋语言"]):
        for x, cap in enumerate((2, 4, 8)):
            row = data["caps"][cap]
            ax.bar(x, row["work_s"], color=["#7894b7", "#53a897", "#deb06b"][x], width=.65)
            ax.scatter([x - .12, x, x + .12], row["work_samples_s"], color="#364052", s=18, zorder=3)
            ax.text(x, max(row["work_samples_s"]) + 4, f"{row['work_s']:.1f}", ha="center", fontsize=12)
        ax.set_xticks([0, 1, 2], ["2", "4", "8"])
        ax.set_xlabel("每卡命令并发上限", fontproperties=FONT, fontsize=12)
        ax.set_title(label, fontproperties=FONT, fontsize=14)
        ax.set_ylim(0, max(max(c["work_samples_s"]) for c in data["caps"].values()) * 1.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("整批完成时间／秒", fontproperties=FONT, fontsize=12)
    fig.text(.03, .23, "柱为中位数，黑点为三次实测；计时含命令导入、准备、计算和 GPU 归还。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .16, "所有档位固定八个预建容器；容器准备、扫描服务和最终清理另计。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .09, "每条轨迹的训练与评分顺序执行；更多并发仍受最长轨迹和资源竞争影响。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .025, "真实 GPU 工具实验，零策略训练步；离线曲线用于选候选，端到端收益待验证。",
             fontproperties=FONT, fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-capacity-repeats.{suffix}")
    plt.close(fig)


def plot_tail(results):
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=.22, right=.96, bottom=.35, top=.74)
    labels = []
    for group, (data, label) in enumerate(zip(results, ["纯语言", "视觉＋语言"])):
        for index, cap in enumerate((2, 4, 8)):
            y = group * 3.8 + index
            row = data["caps"][cap]
            ax.barh(y, row["work_s"], color="#b3c6d8", height=.56,
                    label="实测整批时间" if y == 0 else None)
            ax.scatter(row["observed_work_bound_s"], y, marker="D", color="#238b83", s=52,
                       label="累计持卡时间 ÷ 并发" if y == 0 else None, zorder=3)
            ax.scatter(row["observed_chain_bound_s"], y, marker="o", color="#bc6a38", s=52,
                       label="最长轨迹两条命令持卡之和" if y == 0 else None, zorder=3)
            labels.append((y, f"{label}／{cap} 并发"))
    ax.set_yticks([x[0] for x in labels], [x[1] for x in labels], fontproperties=FONT, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("秒；各档取三轮中位数", fontproperties=FONT, fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(.19, .91), prop=FONT, frameon=False)
    fig.text(.03, .95, "八并发后，最长轨迹更接近整批完成时间", fontproperties=FONT, fontsize=17)
    fig.text(.03, .21, "同一卡最多同时持有 n 份许可：累计持卡秒数 ÷ n 给出工作量下界。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .14, "同一轨迹先训练再评分：两条命令持卡时间之和给出依赖链下界。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .07, "两个下界均用本档实际耗时事后计算；持卡含准备，图中量度为准入占用。",
             fontproperties=FONT, fontsize=11)
    fig.text(.03, .02, "它们用于解释瓶颈位置，跨并发预测还需估计任务变慢程度。",
             fontproperties=FONT, fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-capacity-tail.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", type=Path)
    parser.add_argument("heterogeneous", type=Path)
    args = parser.parse_args()
    results = [analyze(args.language), analyze(args.heterogeneous)]
    plot(results)
    plot_tail(results)
