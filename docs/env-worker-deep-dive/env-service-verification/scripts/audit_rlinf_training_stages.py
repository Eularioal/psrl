"""Audit the completed Science training arms without starting workers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

ARMS = {
    "episode_static": "fixed",
    "command_static": "fixed",
    "command_elastic": "resident",
    "rlinf_native_tools": "fixed",
}


def read_json(path):
    return json.loads(path.read_bytes())


def summarize(values):
    return {"count": len(values), "mean": mean(values), "p95": quantiles(values, n=100, method="inclusive")[94]}


def summarize_arm(episodes, work, expects_session):
    samples = defaultdict(list)
    compute_by_gpu = defaultdict(list)
    files = sorted(episodes.glob("*/episode.json"))
    for path in files:
        episode = read_json(path)
        commands = episode["commands"]
        queries = episode["queries"]
        if episode["status"] != "complete" or len(commands) != 2 or len(queries) != 3:
            raise ValueError(f"Unexpected trajectory workload at {path}.")

        first_reply = queries[0]["finished_at"]
        admission = commands[0]["admission"]
        submitted = admission["requested_at"]
        admitted = admission["admitted_at"]
        last_reply = queries[-1]["finished_at"]
        finished = episode["finished_at"]
        lease = episode.get("lease_granted_at")
        if not first_reply <= submitted <= admitted <= last_reply <= finished:
            raise ValueError(f"Unordered rollout timestamps at {path}.")
        if (lease is not None) != expects_session:
            raise ValueError(f"Unexpected session lease path at {path}.")
        if lease is not None:
            if not first_reply <= lease <= submitted:
                raise ValueError(f"Unordered session timestamps at {path}.")
            samples["first_reply_to_session_grant_s"].append(lease - first_reply)
            samples["session_grant_to_gpu_submission_s"].append(submitted - lease)

        samples["first_reply_to_gpu_submission_s"].append(submitted - first_reply)
        samples["gpu_submission_to_admission_s"].append(admitted - submitted)
        samples["first_reply_to_gpu_admission_s"].append(admitted - first_reply)
        samples["last_model_reply_to_trajectory_complete_s"].append(finished - last_reply)
        for command in commands:
            compute = command["result"]["compute_s"]
            samples["gpu_command_compute_s"].append(compute)
            compute_by_gpu[command["admission"]["unit_id"]].append(compute)

    observed = (len(files), len(samples["gpu_command_compute_s"]), 3 * len(files))
    expected = (work["trajectories"], work["commands"], work["requests"])
    if observed != expected:
        raise ValueError(f"Observed and verified workloads differ under {episodes}.")
    result = {name: summarize(values) for name, values in samples.items()}
    result["gpu_command_compute_s_by_unit"] = {unit: summarize(values) for unit, values in sorted(compute_by_gpu.items())}
    return result


def audit(run_dir):
    protocol = read_json(run_dir / "protocol.json")
    verification = read_json(run_dir / "status.json")
    comparison = read_json(run_dir / "comparison.json")
    if verification["status"] != "complete" or comparison["status"] != "complete":
        raise ValueError(f"Comparison under {run_dir} is incomplete.")
    if not verification["arms"]["rlinf_native_tools"]["rlinf_tool_path_verified"]:
        raise ValueError("The native RLinf tool path was not verified.")
    work = comparison["arms"]["rlinf_native_tools"]["work"]
    arms = {}
    for name, mode in ARMS.items():
        verified = verification["arms"][name]
        summary = comparison["arms"][name]
        if not (verified["work_verified"] and verified["physical_release_verified"] and summary["work"] == work):
            raise ValueError(f"Arm {name!r} did not pass workload and release verification.")
        arms[name] = summarize_arm(
            run_dir / name / mode / "episodes", work, expects_session=name != "rlinf_native_tools",
        )
        for field in ("initialization_s", "training_s", "wait_for_gen_s", "launch_to_cleanup_s", "query_p95_s"):
            arms[name][field] = summary[field]
        if "borrow_count" in summary:
            arms[name]["borrow_count"] = summary["borrow_count"]
    protocol_fields = (
        "source_commit", "rlinf_author_commit", "model", "benchmarks", "gpu_layout", "dedicated_cap", "tasks_sha256",
    )
    return {
        "source_run": "/".join(run_dir.parts[-2:]),
        "protocol": {field: protocol[field] for field in protocol_fields},
        "work": work,
        "arms": arms,
    }


def draw_first_command(audit_result, output, font_path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "svg.fonttype": "path",
        "font.size": 12,
        "text.color": "#172536",
        "xtick.color": "#41546a",
        "ytick.color": "#172536",
    })
    figure, ax = plt.subplots(figsize=(8, 4.45), dpi=100)
    figure.subplots_adjust(left=0.205, right=0.94, top=0.66, bottom=0.24)
    figure.text(0.055, 0.9, "首轮模型回复后，GPU 命令还要等多久？", fontsize=21)
    work = audit_result["work"]
    figure.text(
        0.055, 0.81, f"Science 视觉任务 · {work['steps']} 步 · 每组 {work['trajectories']} 条轨迹的均值",
        fontsize=13, color="#41546a",
    )

    labels = ("Command 静态池", "PSRL 完整方案", "RLinf 工具池")
    rows = ("command_static", "command_elastic", "rlinf_native_tools")
    phase_styles = (
        ("等待会话获批", "#255486", "white"),
        ("获批后到提交", "#e5a746", "#172536"),
        ("提交后到放行", "#097665", "white"),
    )
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#dfe6ef")
    for row, name in enumerate(rows):
        arm = audit_result["arms"][name]
        to_grant = arm.get("first_reply_to_session_grant_s", {}).get("mean", 0.0)
        to_submit = arm["first_reply_to_gpu_submission_s"]["mean"]
        queue = arm["gpu_submission_to_admission_s"]["mean"]
        left = 0.0
        for elapsed, (label, color, color_text) in zip((to_grant, to_submit - to_grant, queue), phase_styles):
            ax.barh(row, elapsed, left=left, height=0.53, color=color, label=label if row == 0 else None)
            if elapsed >= 5:
                ax.text(left + elapsed / 2, row, f"{elapsed:.1f}", ha="center", va="center", color=color_text)
            left += elapsed
        ax.text(left + 1.5, row, f"{left:.1f} 秒", va="center")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.invert_yaxis()
    largest = max(audit_result["arms"][name]["first_reply_to_gpu_admission_s"]["mean"] for name in rows)
    ax.set_xlim(0, largest * 1.15)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_xlabel("自首轮模型回复起（秒）", labelpad=8)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 1.05), frameon=False)
    ax.spines[:].set_visible(False)
    warm_submit = audit_result["arms"]["rlinf_native_tools"]["first_reply_to_gpu_submission_s"]["mean"]
    figure.text(
        0.055, 0.07, f"RLinf 约 {warm_submit * 1000:.0f} 毫秒即提交，随后仍等待空闲工具槽位。",
        fontsize=12, color="#41546a",
    )
    for extension in (".png", ".svg"):
        figure.savefig(output.with_suffix(extension), facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--font", type=Path, default=Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf"))
    args = parser.parse_args()
    result = audit(args.run_dir)
    if args.figure:
        draw_first_command(result, args.figure, args.font)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
