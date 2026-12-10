"""Plot completed heterogeneous comparisons and explain observer isolation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def main(args):
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    labels = ["Episode静态", "Command静态", "RLinf适配", "DynaRL适配", "完整方案"]
    colors = ["#8b99ad", "#6d9bc4", "#a08ac2", "#e3aa55", "#349c86"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.4), dpi=100, sharey=True)
    fig.patch.set_facecolor("#f5f8fc")
    stages = ["policy_acceptance-2", "comparison-10"]
    for ax, stage, title in zip(axes, stages, ["两步：64轨迹/组", "十步：320轨迹/组"]):
        data = json.loads((args.study / stage / "resource-acceptance.json").read_text())
        values = [row["total_s"] for row in data["rows"]]
        ax.barh(range(5), values, color=colors, height=.57)
        ax.set_yticks(range(5), labels, fontproperties=font, fontsize=11)
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_title(title, fontproperties=font, fontsize=13)
        ax.set_xlabel("组入口至物理清理（秒）", fontproperties=font, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=10.5)
        ax.grid(axis="x", alpha=.15)
        for index, value in enumerate(values):
            ax.text(value + max(values)*.02, index, f"{value:.0f}", va="center", fontsize=11)
    axes[0].invert_yaxis()
    fig.text(.03, .95, "异质Science：五种方法均完成并通过清理", fontproperties=font, fontsize=16)
    fig.text(.03, .89, "r7冻结版 · 148节点 · 1.5B FP16 · 8×H20 · 每档每方法1次", fontproperties=font, fontsize=11)
    fig.text(.03, .14, "十步完整方案比DynaRL少7.51%，比Command静态少25.23%。", fontproperties=font, fontsize=11.5)
    fig.text(.03, .08, "每轨迹2条GPU命令、3次模型请求。四类任务，固定每卡1条命令。",
             fontproperties=font, fontsize=10.5)
    fig.text(.03, .03, "Episode逐轨迹建删容器，其余复用池。共同daemon准备不计入。", fontproperties=font, fontsize=10.5)
    fig.subplots_adjust(left=.19, right=.99, top=.79, bottom=.27, wspace=.17)
    args.output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(args.output / f"rollout-heterogeneous-complete.{suffix}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 7))
    ax.axis("off")

    def text(x, y, value, size=12, color="#24364c"):
        ax.text(x, y, value, fontproperties=font, fontsize=size, color=color)

    text(.1, 6.55, "修复监控误停：进度读取与任务控制分开", 16)
    text(.1, 5.98, "同一场景：GPU任务正常执行，观察端一次读到无效JSON", 12)
    for i, word in enumerate(['{ "events": [', '部分内容', '缺失结尾 ] }']):
        ax.add_patch(Rectangle((.2+i*3.2, 4.95), 3.05, .60, color=["#dce8f4", "#ffddac", "#f5c6c4"][i]))
        text(.35+i*3.2, 5.15, word, 12)
    text(.15, 4.52, "异常字节未留存，框内为教学示意；写端已有临时文件替换。", 10.5)
    text(.15, 3.9, "旧监督器", 12)
    ax.add_patch(Rectangle((2, 3.65), 3.5, .48, color="#6192b9"))
    ax.add_patch(Rectangle((5.5, 3.65), 3.7, .48, color="#d97472"))
    text(2.15, 3.8, "等待实验完成", 11)
    text(5.65, 3.8, "解析异常 → 取消两台任务", 11)
    text(.15, 2.78, "新观察进程", 12)
    ax.add_patch(Rectangle((2, 2.53), 7.2, .48, color="#ecd19f"))
    text(2.15, 2.68, "记录本次读取失败 → 下次继续读取", 11)
    text(.15, 1.94, "新监督进程", 12)
    ax.add_patch(Rectangle((2, 1.69), 7.2, .48, color="#8ed1be"))
    text(2.15, 1.84, "继续执行 → 核对退出码、正式验收和物理清理", 11)
    text(.15, .96, "读取失败表示当前进度未知；正式验收失败仍阻止后续组。", 11.5)
    text(.15, .38, "38项CPU回归通过；新轮GPU结果单独验收。时间条仅示意。", 11)
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.02)
    for suffix in ("png", "svg"):
        fig.savefig(args.output / f"rollout-observer-isolation.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
