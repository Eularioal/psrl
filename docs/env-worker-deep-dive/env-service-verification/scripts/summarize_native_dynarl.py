"""Report completed native DynaRL and complete Env comparisons without extrapolating failures."""

import argparse
import json
from pathlib import Path


def summarize(root):
    result = json.loads((root / "completed-summary.json").read_text())
    names = {"dynarl_native": "DynaRL 原生框架 Algorithm 1 重建", "env_full": "完整 Env 方案",
             "command_static": "Command 静态池", "episode_static": "Episode 静态池"}
    text = ["# DynaRL 与完整 Env 方案：真实 GPU 对照", "",
            "共同条件：DeepSeek-R1-Distill-Qwen-1.5B，FP16，八张 H20，Megatron 0.11／vLLM 0.8.5。",
            "CIFAR-10／COCO 各半，每条工具训练命令 32 epoch，初始训练／生成／前向／环境为 1／2／1／4 卡。",
            "每 step 48 题组，每组两条轨迹，每轨迹两条 GPU 命令、三次模型请求。",
            "两步各 192 轨迹／384 命令／576 请求，十步各 960／1920／2880。每组一次尝试，关闭 MPS。", "",
            "DynaRL 保留八个驻留工具容器，采用原生请求迁移与训练扩容。",
            "Command 与完整方案采用最多 16 个可重置复用容器，完整方案额外启用推理余量共享与整卡借用。",
            "Episode 最多八个容器，按轨迹建删与持卡。每容器 2 CPU、8 GiB 主存。",
            "容器生命周期与并发上限属于完整方法差异，全部时间差不能归为单项分卡策略。", ""]
    calibration = result.get("calibration", {})
    text.append(f"独立校准状态：{calibration.get('status', 'pending')}。校准时间不计入测试，训练输入和输出与测试分开保存。")
    if calibration.get("status") == "complete":
        text.append(f"校准完整用时 {calibration['group_entry_to_cleanup_s']:.2f} 秒，完成 {calibration['trajectories']} 条轨迹。")
    if result.get("profile_coverage"):
        text.extend(["", "| 组件 | 样本数 | 实测卡数 | 覆盖通过 |", "|---|---:|---|---|"])
        for component, row in result["profile_coverage"].items():
            text.append(f"| {component} | {row['count']} | {row['resources']} | {row['adequate']} |")
    for name, case in result["cases"].items():
        text.extend(["", f"## {name}：{case['status']}", "",
                     "| 方法 | 状态 | 完整用时，秒 | 轨迹数 | 创建容器数 |", "|---|---|---:|---:|---:|"])
        for arm, title in names.items():
            row = case.get("arms", {}).get(arm, {"status": "pending"})
            elapsed = row.get("group_entry_to_cleanup_s")
            value = f"{elapsed:.2f}" if elapsed is not None else "未完成"
            text.append(f"| {title} | {row['status']} | {value} | {row.get('trajectories', '')} | {row.get('containers_created', '')} |")
        if case.get("status") == "complete":
            comparison = case["env_full_vs"]["dynarl_native"]
            text.append(f"\n完整方案相对 DynaRL 的时间减少量为 {comparison['saved_s']:.2f} 秒（{comparison['saved_pct']:.2f}%）。负值表示完整方案更慢。")
        else:
            text.append("\n本档未收齐完整对照，不计算本档加速比。")
        text.append(f"Algorithm 1 记录 {case.get('paper_decisions', 0)} 次决策，其中 {case.get('paper_release_actions', 0)} 次提出释放。实际迁移与训练扩容需结合各组日志核验。")
        if case.get("error"):
            text.append(f"审计错误：`{case['error']}`。")
        text.append(f"[本档完整条件与计时分解]({name}/common-comparison.json) · [冻结协议]({name}/protocol.json)")
    text.extend(["", "完整用时从单组启动至物理清理，包含模型与工具初始化，公共 Docker daemon 准备计在组外。",
                 "Algorithm 1 使用本地回归器和单卡副本，Algorithm 2 未复现。共同训练底座通过实验桥接接入 Env，未使用生产 SMG／NIXL。",
                 "校准不足、失败或预算耗尽均停止，保留未完成状态。单次结果只支持本轮条件下的描述性差异。"])
    if result.get("error"):
        text.append(f"\n停止原因：`{result['error']}`。")
    text.extend(["", "[结构化结果](completed-summary.json) · [实验计划](plan.json) · [后台状态](status.json)", ""])
    (root / "experiment-summary.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
