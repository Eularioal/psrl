"""Summarize completed, paired Science tool runs with explicit timing boundaries."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

LABELS = {
    "env_fresh": "Env 逐轨迹创建",
    "env_pool": "Env 容器池",
    "env_pool_headroom": "Env 容器池＋容量余量",
    "rlinf_pool": "RLinf 工具池",
}


def main(root):
    data = json.loads((root / "comparison.json").read_text())
    assert data["completed"], "The paired experiment must complete before summarization."
    rows = data["results"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["settings"]["arm"]].append(row)
    summary = {
        name: {key: mean(row[key] for row in group) for key in ("setup_s", "work_s", "cleanup_s", "total_s")}
        for name, group in grouped.items()
    }
    reference_name = "env_fresh" if "env_fresh" in summary else "env_pool"
    reference = summary[reference_name]["total_s"]
    for row in summary.values():
        row["saved_total_percent_vs_reference"] = 100 * (reference - row["total_s"]) / reference
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    font = FontProperties(fname=str(root / "DroidSansFallback.ttf"))
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    colors = ["#a9bfd9", "#54a989", "#e5ac68"]
    labels = []
    seen = defaultdict(int)
    for index, row in enumerate(rows):
        name = row["settings"]["arm"]
        seen[name] += 1
        labels.append(f"{LABELS[name]} · {seen[name]}")
        left = 0
        for key, color, label in zip(("setup_s", "work_s", "cleanup_s"), colors, ("准备", "执行与等待", "收尾")):
            ax.barh(index, row[key], left=left, color=color, label=label if index == 0 else None)
            left += row[key]
        ax.text(left + 2, index, f"{row['total_s']:.1f}s", va="center", fontsize=11)
    ax.set_yticks(range(len(rows)), labels, fontproperties=font, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(row["total_s"] for row in rows) * 1.16)
    ax.set_xlabel("秒；每次都计入容器准备与清理", fontproperties=font, fontsize=12)
    ax.set_title("同一 Science 任务：容器生命周期对照", fontproperties=font, fontsize=16, pad=15)
    ax.legend(prop=font, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.03,
        0.025,
        "一张 GPU、两个槽位；每次 8 条轨迹 / 16 条 GPU 命令；PSRL 策略训练为 0 步。",
        fontproperties=font,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.27, right=0.97, top=0.88, bottom=0.22)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"comparison.{suffix}")
    plt.close(fig)
    lines = [
        "# Science 容器复用：同任务 GPU 对照",
        "",
        "本轮固定同一张 GPU、两个执行槽位与共同冻结代码，比较容器生命周期及工具后端。",
        "",
        "![同任务容器生命周期用时](comparison.png)",
        "",
        "每次 8 条轨迹，其中 CIFAR-10、COCO 各 4 条；每条执行一次训练和一次独立评分，共 16 条 GPU 命令。",
        "每条视觉训练含 32 个 epoch、128 次优化器更新。这里的更新属于环境视觉模型，PSRL 策略训练为 0 步。",
        "",
        "三组按正序及反序各测一次；下表为两次平均。准备从工具驱动入口计至可派发，执行含排队与任务内重置，收尾包含池和服务关闭。",
        "",
        f"| 方案 | 准备秒 | 执行秒 | 收尾秒 | 合计秒 | 相对{LABELS[reference_name]}节省 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in grouped:
        row = summary[name]
        lines.append(
            f"| {LABELS[name]} | {row['setup_s']:.2f} | {row['work_s']:.2f} | {row['cleanup_s']:.2f} | "
            f"{row['total_s']:.2f} | {row['saved_total_percent_vs_reference']:.2f}% |"
        )
    lines += [
        "",
        "各组的任务评分与更新次数逐任务一致。检查点比较："
        + json.dumps(data["checkpoint_comparison"], ensure_ascii=False)
        + "。",
        "Env 两组保留同一套命令准入和归还，差异主要在容器准备、复用重置与销毁。"
        "RLinf 使用作者 Channel／ToolWorker 和本地固定任务适配。",
        "这轮验证真实视觉 GPU 工具，完整 PSRL 训练、模型请求等待以及大规模容器并发的收益另行验证。",
        "",
        "逐次数据：[comparison.json](comparison.json)；版本：[source-input-audit.json](source-input-audit.json)；",
        "任务一致性：[task-identity.json](task-identity.json)；各组目录中的 physical-release.json 保存物理清理结果。",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
