"""Align accepted Science trajectories with common policy update markers."""

import argparse
import hashlib
import json
from bisect import bisect_left
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean


def read_comparison(root):
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    protocol = read(root / "protocol.json")
    acceptance = read(root / "common-comparison.json")
    if acceptance["status"] != "complete" or not read(root / "source-final-audit.json")["unchanged"]:
        raise ValueError("The comparison must have a complete acceptance receipt and intact source.")
    expected = protocol["groups_per_step"] * protocol["trajectories_per_group"]
    methods = {}
    for method, receipt in acceptance["arms"].items():
        arm = root / method
        status = read(arm / "status.json")
        audit = read(arm / "training-audit.json")["records"]
        jobs = read(arm / "env-control.json")["tool_jobs"]
        submitted = {row["key"]: row["at"] for row in jobs if row["event"] == "submit"}
        completed = {row["key"]: row["at"] for row in jobs if row["event"] == "completed"}
        updates = [row["at"] for row in audit]
        batches = defaultdict(list)
        for path in sorted((arm / "trajectories").glob("*.json")):
            trajectory = read(path)
            batches[bisect_left(updates, trajectory["finished_at"])].append(trajectory)
        if len(updates) != protocol["steps"] or set(batches) != set(range(len(updates))):
            raise ValueError(f"Policy update markers did not cover every trajectory in {method}.")

        steps = []
        for index, (start, end) in enumerate(zip([status["started_at"], *updates], updates)):
            batch = batches[index]
            if len(batch) != expected:
                raise ValueError(f"Unexpected trajectory count in {method} step {index + 1}.")
            latest = max(batch, key=lambda t: t["finished_at"])
            keys = [(f"{t['task']['id']}:{mode}", command)
                    for t in batch for mode, command in zip(("train", "verify"), t["tools"], strict=True)]
            if not all(start <= submitted[key] <= c["pool_requested_at"] <= c["finished_at"]
                       <= completed[key] <= end for key, c in keys):
                raise ValueError(f"Inconsistent command timeline in {method} step {index + 1}.")
            first_submit = min(submitted[key] for key, _ in keys)
            last_tool = max(completed[key] for key, _ in keys)
            last_group = latest["finished_at"]
            if not start <= first_submit <= last_tool <= last_group <= end:
                raise ValueError(f"Inconsistent batch timeline in {method} step {index + 1}.")
            trace = []
            for mode, cmd in zip(("train", "verify"), latest["tools"], strict=True):
                key = f"{latest['task']['id']}:{mode}"
                adm = cmd["admission"]
                phase = next(row for row in adm["phases"] if row["phase"] == "command_execution")
                trace.append({
                    "mode": mode,
                    "gpu": adm["unit_id"],
                    "submit_s": submitted[key] - start,
                    "pool_requested_s": cmd["pool_requested_at"] - start,
                    "pool_entered_s": cmd["pool_entered_at"] - start,
                    "started_s": phase["started_at"] - start,
                    "execution_end_s": phase["finished_at"] - start,
                    "result_s": completed[key] - start,
                })
            steps.append({
                "step": index + 1, "wall_s": end - start,
                "first_tool_submit_s": first_submit - start, "last_tool_result_s": last_tool - start,
                "last_trajectory_s": last_group - start,
                "new_model_tokens": sum(sum(t["response_mask"]) for t in batch),
                "last_trajectory": {
                    "id": latest["task"]["id"], "benchmark": latest["task"]["benchmark"],
                    "tools": trace,
                },
            })
        groups = steps[1:]
        phases = {
            "start_through_first_step_s": steps[0]["wall_s"],
            "later_before_first_tool_s": sum(row["first_tool_submit_s"] for row in groups),
            "later_first_submit_to_last_tool_s": sum(
                row["last_tool_result_s"] - row["first_tool_submit_s"] for row in groups
            ),
            "later_last_tool_to_last_trajectory_s": sum(
                row["last_trajectory_s"] - row["last_tool_result_s"] for row in groups
            ),
            "later_last_trajectory_to_update_s": sum(
                row["wall_s"] - row["last_trajectory_s"] for row in groups
            ),
            "last_update_to_cleanup_s": status["finished_at"] - updates[-1],
        }
        total = status["finished_at"] - status["started_at"]
        if not isclose(sum(phases.values()), total, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Wall phases do not add up for {method}.")
        commands = [command for batch in batches.values() for t in batch for command in t["tools"]]
        methods[method] = {
            "total_s": total, "phases": phases, "steps": steps,
            "command_container_wait_s": mean(c["pool_entered_at"] - c["pool_requested_at"] for c in commands),
            "gpu_admission_wait_s": receipt["command_wait_mean_s"],
            "command_wall_s": receipt["command_wall_mean_s"],
            "placements": receipt.get("placement_modes_at_admission", {}),
        }
    return {"settings": protocol["comparison_conditions"]["common"], "arms": methods, "input_sha256": hashes}


def plot_step_tail(arms, path, *, baseline, baseline_label, title, end_s, resize_s=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch

    font_path = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font = FontProperties(fname=font_path, size=11)
    title_font = FontProperties(fname=font_path, size=15)
    colors = {"pool": "#efac52", "admit": "#a78bdb", "execute": "#377dba", "reply": "#a2b7c4"}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for method, label, y in [(baseline, baseline_label, 1), ("env_full", "完整 Env", 0)]:
        step = arms[method]["steps"][1]
        ax.hlines(y, 0, step["wall_s"], color="#e0e4e8", linewidth=3, zorder=1)
        for command in step["last_trajectory"]["tools"]:
            endpoints = [command[key] for key in ("pool_requested_s", "pool_entered_s", "started_s",
                                                   "execution_end_s", "result_s")]
            for category, left, right in zip(colors, endpoints, endpoints[1:]):
                ax.barh(y, right - left, left=left, height=0.23, color=colors[category], zorder=2)
            label_text = "环境训练" if command["mode"] == "train" else "环境评分"
            ax.text((endpoints[0] + endpoints[-1]) / 2, y + 0.22,
                    f"{label_text} · GPU {command['gpu'].removeprefix('gpu-')}",
                    ha="center", fontproperties=font)
        ax.scatter(step["wall_s"], y, color="#22323c", s=28, marker="D", zorder=4)
        ax.text(step["wall_s"] + 1.6, y - 0.035, f"{step['wall_s']:.1f} s",
                color="#22323c", va="center", fontsize=11)
        ax.text(-2, y, label, ha="right", va="center", fontproperties=font)
    if resize_s is not None:
        ax.annotate(
            f"约 {resize_s:g} 秒启动 4 卡扩容",
            xy=(resize_s, 1.11),
            xytext=(end_s - 43, 1.57),
            ha="right",
            fontproperties=font,
            arrowprops={"arrowstyle": "->", "color": "#41515a", "connectionstyle": "arc3,rad=-0.13"},
        )
    ax.set_xlim(0, end_s)
    ax.set_ylim(-0.47, 1.72 if resize_s is not None else 1.49)
    ax.set_yticks([])
    ax.set_xlabel("距上一步策略更新结束的时间（秒）", fontproperties=font)
    ax.grid(axis="x", color="#d8dee3", alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("left", "top", "right"):
        ax.spines[spine].set_visible(False)
    labels = ("等容器及准备", "入池后等开跑", "命令执行", "归还及返回")
    fig.legend([Patch(color=c) for c in colors.values()], labels, loc="lower center",
               ncol=4, bbox_to_anchor=(0.54, 0.13), frameon=False, prop=font)
    fig.suptitle(title, fontproperties=title_font, y=0.95)
    fig.text(0.5, 0.075, "两行各为本方法最后交付的轨迹。灰线含模型生成等间隔，菱形标出整步结束。",
             ha="center", fontproperties=font, color="#41515a")
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.33, top=0.83)
    fig.savefig(path.with_suffix(".png"), dpi=120, facecolor="white")
    fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision-step-figure", type=Path)
    parser.add_argument("--heterogeneous-step-figure", type=Path)
    args = parser.parse_args()
    output = {path.parent.name: read_comparison(path) for path in args.comparison}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    if args.vision_step_figure:
        plot_step_tail(
            output["author-fair-vision-long-74-20261210-r1"]["arms"], args.vision_step_figure,
            baseline="command_static", baseline_label="Command 静态",
            title="视觉十步对照 · 第 2 步最后交付的 COCO 轨迹", end_s=144,
        )
    if args.heterogeneous_step_figure:
        plot_step_tail(
            output["author-fair-heterogeneous-long-163-20261210-r1"]["arms"],
            args.heterogeneous_step_figure, baseline="dynarl_author", baseline_label="DynaRL",
            title="四任务十步对照 · 第 2 步最后交付的 MNLI 轨迹", end_s=247, resize_s=224,
        )
