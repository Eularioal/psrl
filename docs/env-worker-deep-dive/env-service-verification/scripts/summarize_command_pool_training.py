"""Summarize real PSRL container-reuse arms using only completed, audited work."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

LABELS = {
    "episode_static": "Episode 静态",
    "command_static": "Command 静态",
    "command_elastic": "原完整方案",
    "command_elastic_pool": "完整方案＋容器池",
}


def main(root):
    case = root / "g20-2"
    comparison = json.loads((case / "comparison.json").read_text())
    result = {"status": comparison["status"], "arms": {}, "savings_pct": {}}
    checkpoint_groups = defaultdict(set)
    lines = [
        "# 真实 PSRL 命令级容器复用对照",
        "",
        "固定两张训练卡、三张推理卡、三张环境卡。同轮四组冻结相同代码，每个 unit 四个容器上限。",
        "",
        "旧三组使用 Harbor／Compose，新池使用原生 EnvWorker，量出提供者路径、复用及命令借还的整体接入收益。",
        "",
        "每组 2 个策略 step × 20 个题目组 × 2 条轨迹 = 80 条轨迹；"
        "每条 2 条 GPU 命令、3 次真实模型请求，累计 160 条命令、240 次请求。"
        "环境内视觉模型累计 10240 次更新。",
        "",
        "![已完成组的完整用时](training-comparison.png)",
        "",
        "| 组别 | 初始化 / 秒 | 训练 / 秒 | 含清理总时间 / 秒 | 状态 |",
        "|---|---:|---:|---:|---|",
    ]
    for name in LABELS:
        row = comparison["arms"].get(name, {})
        if not row.get("complete_workload"):
            lines.append(f"| {LABELS[name]} | — | — | — | {row.get('status', '等待执行')} |")
            continue
        mode = "resident" if name.startswith("command_elastic") else "fixed"
        directory = case / name / mode
        records = [json.loads(p.read_text()) for p in directory.glob("episodes/*/episode.json")]
        manifest_paths = list(directory.glob("episodes/*/artifact-manifest.json"))
        for p in manifest_paths:
            entry = json.loads(p.read_text())
            task = entry["task"]
            checkpoint_groups[(task["benchmark"], task["epochs"], task["learning_rate"])].add(entry["sha256"])
        data = dict(row)
        data["artifact_manifests"] = len(manifest_paths)
        data["reward_mean"] = mean(x["reward"] for x in records)
        data["learning_rates"] = sorted({x["learning_rate"] for x in records})
        data["first_reply_to_gpu_admission_mean_s"] = mean(
            x["commands"][0]["admission"]["admitted_at"] - x["queries"][0]["finished_at"] for x in records
        )
        data["command_gpu_wait_mean_s"] = mean(
            c["admission"]["admitted_at"] - c["admission"]["requested_at"] for x in records for c in x["commands"]
        )
        events = directory / "pool-events.json"
        if events.exists():
            content = json.loads(events.read_text())
            data["containers_created"] = sum(x["event"] == "create" for x in content["events"])
            data["pool_final"] = content["pool"]
            data["cross_container_trajectories"] = sum(
                len({x.get("container") for x in row["commands"]}) > 1 for row in records
            )
            data["container_wait_mean_s"] = mean(
                x["pool_entered_at"] - x["pool_requested_at"] for row in records for x in row["commands"]
            )
        else:
            data["containers_created"] = len(records)
        result["arms"][name] = data
        lines.append(
            f"| {LABELS[name]} | {row['initialization_s']:.2f} | {row['training_s']:.2f} | "
            f"{row['launch_to_cleanup_s']:.2f} | 完成并验收 |"
        )
    method = result["arms"].get("command_elastic_pool")
    if method:
        for name, row in result["arms"].items():
            if name != "command_elastic_pool":
                result["savings_pct"][name] = {
                    k: 100 * (1 - method[k] / row[k]) for k in ("training_s", "launch_to_cleanup_s")
                }
    result["checkpoint_variants_by_same_action"] = {
        "|".join(map(str, k)): len(v) for k, v in checkpoint_groups.items()
    }
    lines += [
        "",
        "真实模型采样会产生不同动作与 token 长度，评分按实际任务和学习率核验。"
        "短档顺序单次对照用于验证接入和观测收益，长期效果待相应实验。",
        "",
        "[完整数据](training-summary.json) · [四组协议](g20-2/protocol.json) · "
        "[后台状态](poll-queue.json) · [版本修复差异](changes-from-attempt1.json)。",
    ]
    (root / "training-summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps({"status": result["status"], "completed": list(result["arms"]), "savings": result["savings_pct"]})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
