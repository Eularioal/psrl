"""Plot only audited, completed arms from the aligned five policy training bench."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
ARMS = {
    "episode_static": ("Episode", "fixed", "#878bbd"),
    "command_static": ("Command", "fixed", "#5b91c7"),
    "command_elastic": ("原完整", "resident", "#67aa8c"),
    "history_peak": ("历史峰值", "resident", "#db9457"),
    "rlinf_native_tools": ("RLinf 工具", "fixed", "#b77caa"),
}


def read(path):
    return json.loads(path.read_text())


def summarize(case):
    protocol = read(case / "protocol.json")
    comparison = read(case / "comparison.json")
    state = read(case / "status.json")
    if comparison["status"] != "complete" or state["status"] != "complete":
        raise ValueError("The five policy case is incomplete.")
    summaries = {}
    for name, (_, mode, _) in ARMS.items():
        audit = state["arms"][name]
        for check in ("work_verified", "physical_release_verified", "container_lifecycle_verified"):
            if not audit.get(check):
                raise ValueError(f"Required audit {check!r} failed for {name!r}.")
        row = comparison["arms"][name]
        if row["work"] != protocol["expected"]:
            raise ValueError(f"The completed workload differs for {name!r}.")
        if name == "rlinf_native_tools" and not audit.get("rlinf_tool_path_verified"):
            raise ValueError("The independent native tool path was not verified.")
        records = [read(path) for path in (case / name / mode / "episodes").glob("*/episode.json")]
        if len(records) != protocol["expected"]["trajectories"]:
            raise ValueError(f"Trajectory records are missing for {name!r}.")
        waits = [
            command["admission"]["admitted_at"] - command["started_at"]
            for record in records
            for command in record["commands"]
        ]
        prep = [record["container_ready_at"] - record["queries"][0]["finished_at"] for record in records]
        cleanup = [record["finished_at"] - record["queries"][-1]["finished_at"] for record in records]
        result = read(case / name / "analysis.json")
        summaries[name] = dict(
            row,
            submitted_to_admitted_mean_s=statistics.mean(waits),
            first_reply_to_container_ready_mean_s=statistics.mean(prep),
            last_reply_to_complete_mean_s=statistics.mean(cleanup),
            steps=result["steps"],
        )
    peak = summaries["history_peak"]
    return dict(
        case=str(case),
        workload=protocol["expected"],
        arms=summaries,
        history_peak_savings_pct={
            name: {
                metric: 100 * (row[metric] - peak[metric]) / row[metric]
                for metric in ("launch_to_cleanup_s", "training_s", "query_p95_s")
                if row[metric] > 0
            }
            for name, row in summaries.items()
            if name != "history_peak"
        },
        interpretation=(
            "One run per policy on the same node. Static native RLinf tool placement uses no Env admission."
        ),
        latency_boundary="Command submission to admission, including each backend's request transport and queue.",
    )


def save_plot(fig, output, stem):
    for axis in fig.axes:
        for tick in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
            tick.set_fontproperties(FONT)
            tick.set_fontsize(11)
    for extension in ("png", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=150, facecolor="white")
    plt.close(fig)


def draw(report, output):
    names = list(ARMS)
    labels = [ARMS[name][0] for name in names]
    colors = [ARMS[name][2] for name in names]
    rows = report["arms"]
    steps = report["workload"]["steps"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    fig.subplots_adjust(left=0.19, right=0.9, bottom=0.14, top=0.85)
    init = [rows[name]["initialization_s"] for name in names]
    train = [rows[name]["training_s"] for name in names]
    totals = [rows[name]["launch_to_cleanup_s"] for name in names]
    other = [total - a - b for total, a, b in zip(totals, init, train, strict=True)]
    ax.barh(labels, init, color="#a4bfd5", label="初始化")
    ax.barh(labels, train, left=init, color="#79b59d", label="采样与策略训练")
    ax.barh(labels, other, left=[a + b for a, b in zip(init, train, strict=True)], color="#d5b79b", label="其他与清理")
    for index, total in enumerate(totals):
        ax.text(total, index, f"  {total:.1f}", va="center", fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) * 1.14)
    ax.set_xlabel("从组启动到物理清理的用时（秒）", fontproperties=FONT, fontsize=12)
    ax.set_title(f"同工作量 {steps} 步，五种调度路径", fontproperties=FONT, fontsize=14, pad=36)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, prop=FONT, frameon=False)
    save_plot(fig, output, "aligned-runtime")
    for metric, title, stem in (
        ("submitted_to_admitted_mean_s", "GPU 命令从提交到准入的平均等待", "aligned-gpu-wait"),
        ("query_p95_s", "模型请求 P95，展示环境扩容的局部代价", "aligned-model-latency"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.6))
        fig.subplots_adjust(left=0.19, right=0.9, bottom=0.14, top=0.85)
        values = [rows[name][metric] for name in names]
        ax.barh(labels, values, color=colors)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.2 if max(values) > 0 else 1)
        for index, value in enumerate(values):
            ax.text(value, index, f"  {value:.2f}", va="center", fontsize=11)
        ax.set_xlabel("秒", fontproperties=FONT, fontsize=12)
        ax.set_title(f"{steps} 步  {title}", fontproperties=FONT, fontsize=13)
        save_plot(fig, output, stem)
    for metric, title, stem in (
        ("actor/entropy", "策略熵", "aligned-entropy"),
        ("actor/pg_loss", "策略梯度损失", "aligned-policy-loss"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.6))
        fig.subplots_adjust(left=0.16, right=0.94, bottom=0.21, top=0.83)
        for name in names:
            points = sorted((int(step), row[metric]) for step, row in rows[name]["steps"].items() if metric in row)
            if points:
                ax.plot(
                    [x for x, _ in points],
                    [y for _, y in points],
                    marker="o",
                    color=ARMS[name][2],
                    label=ARMS[name][0],
                )
        ax.set_xlabel("PSRL 策略训练 step", fontproperties=FONT, fontsize=12)
        ax.set_title(f"{steps} 步  {title}，用于训练行为核对", fontproperties=FONT, fontsize=13)
        ax.legend(prop=FONT, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
        save_plot(fig, output, stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    summary = summarize(args.case.resolve())
    draw(summary, args.case)
    (args.case / "aligned-comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
