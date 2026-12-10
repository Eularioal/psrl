"""Offline, non-overlapping wall stages and nested command timings for accepted arms.

Run with the policy_acceptance-2 directory and an output JSON path. No GPU,
experiment process, frozen source or input file is modified.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def analyze(root):
    inputs = {}

    def read(path):
        raw = path.read_bytes()
        inputs[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    receipt = read(root / "resource-acceptance.json")
    assert receipt["accepted"] and len(receipt["rows"]) == 5
    rows = []
    for accepted in receipt["rows"]:
        arm = root / accepted["arm"]
        status = read(arm / "status.json")
        audit = read(arm / "training-audit.json")["records"]
        control = read(arm / "env-control.json")["events"]
        events = read(arm / "pool-events.json")["events"]
        trajectories = [read(p) for p in sorted((arm / "trajectories").glob("*.json"))]
        commands = [e for e in events if e.get("event") == "command"]
        ready = {e["rollout_ready"]: e["at"] for e in control if "rollout_ready" in e}
        assert status["status"] == "complete" and status["physical_release"]
        assert len(audit) == 2 and len(trajectories) == 64 and len(commands) == 128
        steps = []
        for record in audit:
            step, end = record["step"], record["at"]
            start = ready[step]
            batch = [t for t in trajectories if start <= t["finished_at"] <= end]
            assert len(batch) == 32
            last = max(t["finished_at"] for t in batch)
            terminal = [e["at"] for e in events if e.get("event") == "trajectory_finished"
                        and start <= e["at"] <= end]
            recall = next(e["at"] for e in control if e.get("training_return") == step)
            barrier = next(e["at"] for e in control if e.get("barrier_version") == step)
            steps.append({"step": step, "ready_at": start, "update_at": end,
                          "trajectory_production_s": last - start, "update_tail_s": end - last,
                          "training_recall_completed_s": recall - start,
                          "barrier_completed_s": barrier - start,
                          "first_trajectory_finished_s": min(terminal) - start,
                          "last_tool_finished_s": max(e["finished_at"] for e in commands
                                                      if start <= e["finished_at"] <= end) - start,
                          "active_s": end - start})
        stages = {"startup_s": ready[1] - status["started_at"],
                  "trajectory_production_s": sum(s["trajectory_production_s"] for s in steps),
                  "update_tail_s": sum(s["update_tail_s"] for s in steps),
                  "interstep_s": ready[2] - audit[0]["at"],
                  "ending_s": status["finished_at"] - audit[-1]["at"]}
        assert min(stages.values()) >= 0
        total = status["finished_at"] - status["started_at"]
        assert abs(sum(stages.values()) - total) < 1e-5
        assert abs(total - accepted["total_s"]) < 1e-5
        outer, phases = defaultdict(list), defaultdict(list)
        for command in commands:
            execution = next(p for p in command["admission"]["phases"]
                             if p["phase"] == "command_execution")
            values = {
                "pool_wait_and_setup_s": command["pool_entered_at"] - command["pool_requested_at"],
                "preexecution_admission_s": execution["started_at"] - command["pool_entered_at"],
                "execution_s": execution["finished_at"] - execution["started_at"],
                "return_and_postprocess_s": command["finished_at"] - execution["finished_at"],
            }
            assert min(values.values()) >= 0
            assert abs(sum(values.values()) - (command["finished_at"] - command["pool_requested_at"])) < 1e-5
            for name, value in values.items():
                outer[name].append(value)
            result = command["result"]
            for name in ("preparation_s", "compute_s", "task_wall_s"):
                outer[name].append(result[name])
            for phase in result["phases"]:
                phases[phase["phase"]].append(phase["elapsed_s"])
        phase_summary = {name: {"count": len(values), "mean_when_present_s": mean(values),
                                "mean_per_command_s": sum(values) / len(commands)}
                         for name, values in phases.items()}
        means = {name: mean(values) for name, values in outer.items()}
        torch_import = phase_summary["torch_import"]["mean_per_command_s"]
        breakdown = {"torch_import_s": torch_import,
                     "other_preparation_s": means["preparation_s"] - torch_import,
                     "compute_s": means["compute_s"],
                     "other_execution_s": means["execution_s"] - means["preparation_s"] - means["compute_s"]}
        assert min(breakdown.values()) >= 0
        rows.append({"arm": accepted["arm"], "total_s": total, "wall_stages": stages,
                     "steps": steps, "command_count": len(commands), "command_mean": means,
                     "execution_breakdown_mean": breakdown, "task_phases": phase_summary,
                     "admission_wait_mean_s": accepted["workload"]["command_wait_mean_s"]})
    return {"source": str(root), "runtime_fingerprint": receipt["runtime_fingerprint"],
            "policy_fingerprint": receipt["policy_fingerprint"], "input_sha256": inputs,
            "boundary_notes": [
                "Wall stages are disjoint; trajectory production overlaps training and recall.",
                "Trajectory finished_at marks group result assembly, not pure inference completion.",
                "Recall is completion, not request start. The shaded window is not GPU kernel time.",
                "Command means cover 128 concurrent commands and cannot be added to job wall time.",
                "Other preparation includes CUDA work; execution is not exact GPU occupancy.",
                "Episode per-command admission excludes initial session admission."], "rows": rows}


def plot(data, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch

    font_path = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font = FontProperties(fname=font_path)
    matplotlib.font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": font.get_name(), "font.size": 12})
    labels = ["Episode 静态", "Command 静态", "RLinf 适配", "DynaRL 适配", "完整方案"]
    colors = ["#e8b658", "#b7c7dc", "#39a58b", "#c7afd9"]
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=100)
    left = [0.] * 5
    for key, label, color in zip(
        ["torch_import_s", "other_preparation_s", "compute_s", "other_execution_s"],
        ["torch 导入", "其余准备（含 CUDA）", "任务计算", "启动/返回等其余执行"], colors):
        values = [r["execution_breakdown_mean"][key] for r in data["rows"]]
        ax.barh(range(5), values, left=left, color=color, label=label)
        for i, value in enumerate(values):
            if value > .8:
                ax.text(left[i] + value / 2, i, f"{value:.2f}", ha="center", va="center", fontsize=11)
        left = [a + b for a, b in zip(left, values)]
    for i, total in enumerate(left):
        ax.text(total + .12, i, f"{total:.2f}", va="center")
    ax.set_yticks(range(5), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 9.3)
    ax.set_xlabel("每条命令执行区间均值（秒；各128条）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.03, .95, "拿到 GPU 额度后，时间主要花在哪里？", fontsize=17)
    fig.text(.03, .88, "两步五组实测 · 1.5B / 8×H20 / CIFAR＋COCO · 每方法一次", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(-.25, -.25), ncol=2, frameon=False, fontsize=11)
    fig.text(.03, .045, "执行区间含准备与控制开销；多命令并行，累计秒数不等于整批时间。", fontsize=11)
    fig.subplots_adjust(left=.23, right=.98, top=.79, bottom=.31)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"rollout-short-command-stages.{suffix}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    ticks, names = [], []
    for i, row in enumerate(data["rows"][-2:]):
        for j, step in enumerate(row["steps"]):
            y = (i * 2 + j) * 1.5
            ax.barh(y, step["trajectory_production_s"], height=.28, color="#3b82b6")
            ax.barh(y, step["update_tail_s"], left=step["trajectory_production_s"], height=.28, color="#edb44f")
            recall = step["training_recall_completed_s"]
            ax.barh(y + .4, step["active_s"] - recall, left=recall, height=.22, color="#b7d9c9")
            ax.plot(step["barrier_completed_s"], y + .4, "|", color="#742aa2", markersize=15, markeredgewidth=2)
            ax.text(step["active_s"] + 1.2, y, f'{step["active_s"]:.2f}', va="center", fontsize=11)
            ticks.append(y + .1)
            names.append(f'{["DynaRL", "完整方案"][i]} 第{j+1}步')
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("各步推理就绪后经过时间（秒）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.03, .95, "rollout 与训练重叠，分项计时不能直接相加", fontsize=16)
    fig.text(.03, .88, "上行：轨迹产出至更新结束；下行：训练卡召回完成后的时间窗", fontsize=11)
    ax.legend(handles=[Patch(color="#3b82b6", label="轨迹结果汇齐前"),
                       Patch(color="#edb44f", label="汇齐至更新完成"),
                       Patch(color="#b7d9c9", label="召回后时间窗（含等待）"),
                       Patch(color="#742aa2", label="生成副本恢复屏障")],
              loc="upper left", bbox_to_anchor=(-.25, -.24), ncol=2, fontsize=11, frameon=False)
    fig.text(.03, .045, "下行与上行共用时间轴；绿色不是纯训练计算。每方法2步，各一次。", fontsize=11)
    fig.subplots_adjust(left=.24, right=.98, top=.79, bottom=.31)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"rollout-short-overlap.{suffix}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    data = analyze(args.root)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    if args.figures:
        plot(data, args.figures)
    for row in data["rows"]:
        print(row["arm"], {k: round(v, 3) for k, v in row["wall_stages"].items()})


if __name__ == "__main__":
    main()
