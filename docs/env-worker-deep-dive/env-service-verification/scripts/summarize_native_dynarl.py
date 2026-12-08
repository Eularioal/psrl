"""Write the native comparison's final explanation after its bounded background run."""

import argparse
import json
import time
from pathlib import Path


def summarize(root):
    result = json.loads((root / "completed-summary.json").read_text())
    names = {"rlinf_static": "RLinf 固定分区", "rlinf_dynamic": "RLinf 作者动态", "dynarl_native": "DynaRL 原生框架策略重建"}
    text = ["# 原生框架对照：完成量与效果", "",
            "三组使用相同 Science 接口，每轨迹新建容器，最终回复后删除，跨轨迹复用关闭。",
            "DynaRL 组是论文 Algorithm 1 的本地重建，保留作者迁移和扩容，覆盖范围见主报告。", "",
            "共同条件：DeepSeek-R1-Distill-Qwen-1.5B、FP16、八张 H20、原生 Megatron 0.11／vLLM 0.8.5。",
            "CIFAR-10／COCO 各半，每条工具训练命令 32 epoch。初始训练／生成／前向／环境为 1／2／1／4 卡。",
            "八个工具槽，最多八容器，每容器 2 CPU、8 GiB 主存。每组两步，每步 48 题组、每组两条轨迹。",
            "每组累计 192 条轨迹、384 条 GPU 命令、576 次模型请求。各组一次尝试。", "",
            "| 方法 | 完成状态 | 完整用时（秒） | 轨迹数 | 新建容器数 |",
            "|---|---|---:|---:|---:|"]
    complete = []
    for name, title in names.items():
        row = result["arms"].get(name, {"status": "not_started"})
        elapsed = row.get("group_entry_to_cleanup_s")
        elapsed_text = f"{elapsed:.2f}" if elapsed is not None else "—"
        text.append(f"| {title} | {row['status']} | {elapsed_text} | {row.get('trajectories', '—')} | {row.get('fresh_containers', '—')} |")
        if row["status"] == "complete":
            complete.append((title, elapsed))
    text.extend(["", "完整用时从该组启动至物理清理，包含模型和工具服务初始化，公共 Docker daemon 准备计在组外。",
                 "独立校准使用两步、每步 16 题组，不计入各组测试用时。", ""])
    calibration = result.get("calibration", {})
    if calibration.get("status") == "complete":
        text.append(f"校准已完成：{calibration['steps']} 步、{calibration['trajectories']} 条轨迹、"
                    f"{calibration['gpu_commands']} 条 GPU 命令、{calibration['logical_model_requests']} 次模型请求，"
                    f"完整用时 {calibration['group_entry_to_cleanup_s']:.2f} 秒；"
                    f"{calibration['migrated_trajectories']} 条轨迹经过迁移。"
                    f"新建 {calibration['fresh_containers']} 个容器，全部删除={calibration['all_removed']}，"
                    f"GPU 物理释放={calibration['physical_release']}。")
    if result.get("profile_coverage"):
        text.extend(["", "| 校准阶段 | 吞吐样本数 | 实测 GPU 数 | 所需范围覆盖 |",
                     "|---|---:|---|---|"])
        for component, row in result["profile_coverage"].items():
            text.append(f"| {component} | {row['count']} | {row['resources']} | {row['adequate']} |")
        text.extend(["", "生成和训练候选需要覆盖 1—3 卡，前向阶段保持一卡。缺失档位时停止速度对照，避免用未测外推当作论文画像。", ""])
    comparisons = result.get("comparison", {})
    if comparisons:
        for name, row in comparisons.items():
            verb = "减少" if row["paper_saved_s"] >= 0 else "增加"
            text.append(f"相对{names[name]}，DynaRL 重建的完整用时{verb} {abs(row['paper_saved_s']):.2f} 秒（{abs(row['paper_saved_pct']):.2f}%）。")
        actions = result["arms"]["dynarl_native"].get("paper_release_actions", 0)
        text.append(f"论文规划器实际触发 {actions} 次释放决策。单轮耗时差异仍包含运行波动。")
        if not actions:
            text.append("本轮没有执行新增分卡动作，因此尚无证据把耗时差异归为 Algorithm 1 的分卡收益。")
    else:
        text.append("本轮没有收齐同工作量的完整对照，因此不计算加速比。")
    if result.get("error"):
        text.extend(["", f"停止原因：`{result['error']}`。失败与未启动组保留在汇总中。"])
    if complete:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
        fig, ax = plt.subplots(figsize=(8, 3.8), dpi=120)
        ax.barh(range(len(complete)), [row[1] for row in complete], color=["#80b2ec", "#8ad1b0", "#f8b95c"][:len(complete)])
        ax.set_yticks(range(len(complete)), [row[0] for row in complete], fontproperties=font, fontsize=11)
        ax.set_xlabel("组启动至物理清理（秒），仅展示完成组", fontproperties=font, fontsize=12)
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(root / "completed-time.png")
        plt.close(fig)
        text.extend(["", "![已完成组的完整用时](completed-time.png)"])
    text.extend(["", "本轮用于原生接口和论文策略接入验收；我们的完整 Env 方案与容器复用消融未纳入这三组。",
                 "[机器可读结果](completed-summary.json) · [冻结条件](evaluation/protocol.json) · [源码变更审计](prelaunch-audit.json)", ""])
    (root / "experiment-summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 15000
    while args.wait:
        state_path = args.root / "status.json"
        if not state_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("The experiment did not publish its initial status.")
            time.sleep(1)
            continue
        state = json.loads(state_path.read_text())
        if state["status"] != "running" and (args.root / "completed-summary.json").exists():
            result = json.loads((args.root / "completed-summary.json").read_text())
            if result["status"] == state["status"]:
                break
        if time.monotonic() >= deadline:
            raise TimeoutError("Final report wait exceeded its bounded budget.")
        time.sleep(15)
    summarize(args.root)
