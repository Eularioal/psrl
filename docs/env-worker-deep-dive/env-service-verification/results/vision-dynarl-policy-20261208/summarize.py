"""Audit completed GPU comparisons and render their measured time boundaries."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
ARMS = ["episode_static", "command_static", "dynarl_algorithm1", "command_elastic"]
LABELS = ["Episode 静态", "Command 静态", "DynaRL 算法 1", "我们的完整方案"]


def read(path):
    return json.loads(path.read_text())


def main():
    rows = []
    for steps in (2, 10):
        reference = read(ROOT / f"g20-{steps}/dynarl_algorithm1/source-manifest.json")
        for arm in ARMS:
            folder = ROOT / f"g20-{steps}" / arm
            result = read(folder / "arm-result.json")
            data = read(folder / "analysis.json")
            assert result["status"] == "complete"
            assert all(result[key] for key in ("physical_release_verified", "partition_policy_verified", "hold_mode_verified", "placement_verified", "work_verified", "benchmarks_verified"))
            assert not result["source_changes"]
            assert read(folder / "source-manifest.json") == reference
            assert len(data["steps"]) == steps
            assert (data["episodes_completed"], data["commands_completed"], data["queries_completed"]) == (steps * 40, steps * 80, steps * 120)
            physical = read(folder / "final-resource-check.json")
            assert all(not gpu["pids"] and gpu["used_mb"] < 1 for gpu in physical["gpus"].values())
            handover_path = folder / "handover.json"
            handover = read(handover_path) if handover_path.exists() else {"transitions": [], "restorations": [], "errors": []}
            assert not handover["errors"]
            rows.append({
                "steps": steps, "arm": arm,
                "total_s": data["launch_to_cleanup_s"],
                "initialization_s": data["status"]["initialization_s"],
                "training_steps_s": data["timing_totals"]["timing_s/step"],
                "environment_wait_mean_s": data["environment_wait_s"]["mean"],
                "model_request_p95_s": data["query_latency_s"]["p95"],
                "borrow_transitions": len(handover["transitions"]),
                "restorations": len(handover["restorations"]),
                "work": result["work"],
                "nonzero_gradient_steps": sum(v.get("actor/grad_norm", 0) != 0 for v in data["steps"].values()),
                "analysis_sha256": hashlib.sha256((folder / "analysis.json").read_bytes()).hexdigest(),
            })
    output = {"scope": "Existing completed single sequential run per arm. Real GPU scheduling workload. Command static and both dynamic arms have zero policy gradients.", "source_commit": read(ROOT / "plan.json")["commit"], "same_source_manifest_verified": True, "all_eight_physical_releases_verified": True, "rows": rows}
    (ROOT / "completed-comparison.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "font.size": 12, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4))
    for ax, steps in zip(axes, (2, 10)):
        selected = [r for r in rows if r["steps"] == steps]
        run = [r["training_steps_s"] for r in selected]
        overhead = [r["total_s"] - r["training_steps_s"] for r in selected]
        ax.barh(LABELS, run, color=["#7892ac", "#7892ac", "#db9046", "#238a72"], label="策略 step 累计，含 rollout 等待")
        ax.barh(LABELS, overhead, left=run, color="#dde3e8", label="初始化、清理及其他间隔")
        for i, row in enumerate(selected):
            ax.text(row["total_s"] + 8, i, f'{row["total_s"]:.1f}', va="center")
        ax.invert_yaxis()
        ax.set_xlim(0, max(r["total_s"] for r in selected) * 1.16)
        ax.set_title(f"{steps} 个策略 step · 每组 {steps * 40} 条轨迹 / {steps * 80} 条 GPU 命令", loc="left", fontsize=13)
        ax.set_xlabel("启动至清理总时间（秒）")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("真实 GPU 对照 · 两种动态策略的完整时间接近", fontsize=16)
    fig.text(.18, .92, "彩色为策略 step 累计，灰色为初始化、清理及其他间隔", fontsize=12)
    fig.text(.02, .025, "Qwen3-8B · CIFAR-10 / COCO 各半 · 8 × H20 · 初始训练 2 / 推理 3 / 环境 3\n每组顺序单次运行；两动态组策略梯度为零，比较执行和调度性能。", fontsize=11)
    fig.tight_layout(rect=(0, .09, 1, .95))
    target = ROOT.parents[2] / "experiments/dynarl-policy-results"
    fig.savefig(target.with_suffix(".png"), dpi=100)
    fig.savefig(target.with_suffix(".svg"))
    svg = target.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
