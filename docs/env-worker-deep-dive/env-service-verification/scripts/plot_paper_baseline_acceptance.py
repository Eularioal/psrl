"""Draw the paper planner example and measured request priority evidence."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch


def main():
    root = Path(__file__).resolve().parents[3]
    output = root / "_static/img/paper-baseline-acceptance"
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=130)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.8))
    ax.axis("off")

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def card(x, y, width, height, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), width, height, boxstyle="round,pad=.035,rounding_size=.06", facecolor=color, edgecolor="none"
            )
        )

    text(0.2, 5.53, "论文基线：分卡决策与实际执行分开验收", 16, weight="bold")
    text(0.2, 5.10, "① 教学算例：五张 GPU，工具是瓶颈（CPU 回归已验）", 12)
    colors = {"生成": "#bddbf6", "工具": "#ffd4a3", "训练": "#d8c9ec"}
    for y, names, caption in (
        (4.35, ["生成", "生成", "生成", "工具", "训练"], "调整前：3 生成＋1 工具＋1 训练"),
        (3.40, ["生成", "工具", "工具", "工具", "训练"], "决策后：1 生成＋3 工具＋1 训练"),
    ):
        text(0.3, y + 0.55, caption, 11)
        for index, name in enumerate(names):
            card(0.35 + index * 0.82, y, 0.72, 0.4, colors[name])
            text(0.71 + index * 0.82, y + 0.2, name, 11, ha="center")
    text(4.75, 4.58, "每条轨迹：3 个请求＋2 条命令", 11)
    text(4.75, 4.18, "预测瓶颈：0.5 → 1.5 条轨迹/秒", 11)
    text(4.75, 3.75, "工具可成为接收方", 12, color="#a65400")
    text(4.75, 3.38, "工具换卡已验，闭环待接", 11, color="#9c3f31")
    ax.plot([0.2, 7.8], [3.02, 3.02], color="#bdc8d5", linewidth=1)
    text(0.2, 2.70, "② 单卡实测：同一 vLLM 队列里的三个等待请求", 12)
    text(0.35, 2.29, "执行次序", 11)
    text(1.55, 2.29, "已完成工具调用", 11)
    text(3.62, 2.29, "实际缓存命中", 11)
    text(5.63, 2.29, "为什么排在这里", 11)
    rows = [
        ("1  后期热请求", "2 次", "240 token", "轮数高，同轮缓存更多", "#d4eee1"),
        ("2  后期冷请求", "2 次", "0 token", "轮数优先于缓存长度", "#dfebf9"),
        ("3  初期热请求", "0 次", "240 token", "虽有缓存，完成轮数较少", "#f4e5d4"),
    ]
    for index, row in enumerate(rows):
        y = 1.71 - index * 0.46
        card(0.25, y, 7.5, 0.36, row[4])
        for x, value in zip((0.35, 2.0, 3.8, 5.45), row[:4]):
            text(x, y + 0.18, value, 10.5)
    text(0.25, 0.32, "Qwen2.5-1.5B / H20 / vLLM 0.8.5；单次功能验收，零训练步。", 10)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(output.with_suffix(".png"))
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    tool_migration(root, font)
    placement_gap(root, font)


def placement_gap(root, font):
    """Show why a counted release is insufficient for a cross-component handoff."""
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.2))
    ax.axis("off")
    colors = {"训练": "#d8c9ec", "生成": "#bddbf6", "前向": "#bfdedb", "工具": "#ffd4a3"}

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def box(x, y, w, h, color, edge="none", style="solid"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.03", fc=color, ec=edge, ls=style))

    text(0.2, 4.94, "为什么分卡算法写好后，还需要执行接线？", 16)
    text(0.2, 4.53, "沿用当前八卡起步布局；把 GPU 1 交给工具是教学假设。", 11)
    text(0.3, 4.12, "当前：模型管理器记录 GPU 0—3", 12, color="#31598c")
    text(4.27, 4.12, "独立工具池记录 GPU 4—7", 12, color="#a65400")
    for y, roles in (
        (3.35, ["训练", "生成", "生成", "前向", "工具", "工具", "工具", "工具"]),
        (1.98, ["训练", "工具", "生成", "前向", "工具", "工具", "工具", "工具"]),
    ):
        for index, role in enumerate(roles):
            x = 0.3 + index * 0.93
            box(x, y, 0.79, 0.58, colors[role], "#a65400" if y == 1.98 and index == 1 else "none")
            text(x + 0.395, y + 0.41, str(index), 10, ha="center")
            text(x + 0.395, y + 0.16, role, 12, ha="center")
    ax.plot([4.0, 4.0], [3.26, 4.03], color="#6c8195", linestyle="--")
    text(2.35, 3.00, "目标：GPU 1 从生成转给工具", 12)
    text(2.35, 2.70, "训练仍只持有 GPU 0", 11)
    ax.annotate("", xy=(1.63, 2.62), xytext=(1.63, 3.31), arrowprops={"arrowstyle": "->", "lw": 2})
    box(0.3, 0.85, 3.48, 0.78, "#f7ded9")
    text(0.47, 1.36, "只报告“释放了 1 张”", 12, color="#923f30")
    text(0.47, 1.04, "旧训练管理器可能再申请 GPU 1", 11)
    box(4.08, 0.85, 3.48, 0.78, "#d4eee1")
    text(4.25, 1.36, "完整交接：卡号、归属、状态一致", 12, color="#24634b")
    text(4.25, 1.04, "确认生成释放，工具加载后再接命令", 11)
    text(0.3, 0.45, "工具独立换卡已验；这条跨模型／工具的联合控制路径尚未接通。", 11)
    text(0.3, 0.15, "红框是直接拼接旧接口的风险示例，并非已发生的抢卡实验。", 10)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/paper-placement-integration-gap.{suffix}")
    plt.close(fig)


def tool_migration(root, font):
    """Explain the isolated native tool acceptance without implying model migration."""
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=130)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.5))
    ax.axis("off")

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def box(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.03", fc=color, ec="none"))

    text(0.2, 5.2, "原生工具池实测：换 GPU，保留同一任务的 checkpoint", 15)
    text(0.2, 4.82, "私有节点 148 / H20 / CIFAR-10；1 条训练＋1 条评分；零策略训练步", 11)
    for x, name in ((1.15, "GPU 4"), (3.25, "GPU 5"), (5.35, "GPU 6")):
        text(x + 0.8, 4.37, name, ha="center")
        box(x, 3.47, 1.65, 0.65, "#dce7f1")
        box(x, 0.83, 1.65, 0.65, "#dce7f1")
    text(0.2, 3.77, "① 训练", 12)
    box(1.25, 3.57, 0.70, 0.45, "#f4c58f")
    box(2.04, 3.57, 0.65, 0.45, "#b6dec9")
    text(1.60, 3.80, "训练", 11, ha="center")
    text(2.36, 3.80, "空闲", 11, ha="center")
    text(4.08, 3.80, "未分配", 11, ha="center")
    text(6.18, 3.80, "未分配", 11, ha="center")
    box(1.15, 2.18, 5.85, 0.85, "#e0d9ee")
    text(1.35, 2.80, "CPU 与共享文件目录：checkpoint ＋ 排队的评分请求", 12)
    text(1.35, 2.41, "等训练返回 → 释放旧 worker → 新位置加载 → 恢复请求", 11)
    text(0.2, 2.58, "② 交接", 12)
    ax.annotate("", xy=(1.97, 3.04), xytext=(1.97, 3.46), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.annotate("", xy=(4.08, 1.51), xytext=(4.08, 2.17), arrowprops={"arrowstyle": "->", "lw": 2})
    text(4.35, 1.83, "同一文件，哈希一致", 11, color="#4b367a")
    text(0.2, 1.14, "③ 评分", 12)
    text(1.97, 1.15, "已释放", 11, ha="center")
    box(3.40, 0.93, 1.35, 0.45, "#f4c58f")
    box(5.50, 0.93, 1.35, 0.45, "#b6dec9")
    text(4.08, 1.15, "评分", 11, ha="center")
    text(6.18, 1.15, "空闲槽位", 11, ha="center")
    text(0.2, 0.45, "总容器槽位始终为 2（4 CPU / 16 GiB）；结束后全部释放。", 11)
    text(0.2, 0.15, "已验：独立工具跨卡；待验：与生成、前向、训练的联合分卡。", 11, color="#923f30")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/paper-native-tool-migration.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()


def rollout_ownership():
    """Explain the measured device handoff while retaining the fixed training workflow."""
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.3), dpi=130)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.3))
    ax.axis("off")

    def label(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    colors = {"训练": "#d5c3ee", "推理": "#acd6f6", "环境": "#ffd19e", "前向": "#d2d9df"}
    label(.2, 5, "固定训练流程，只改变 GPU 的持有与交接", 16)
    label(.2, 4.6, "原生八卡验收：GPU 3 固定做前向，其余卡记录唯一归属。", 11)
    rows = [(3.75, "① 同步权重后", ["训练", "推理", "推理", "前向", "环境", "环境", "环境", "环境"]),
            (2.65, "② Rollout 借卡", ["环境", "环境", "推理", "前向", "环境", "环境", "环境", "环境"]),
            (1.55, "③ 首批数据到达", ["训练", "环境", "推理", "前向", "环境", "环境", "环境", "环境"])]
    for y, title, roles in rows:
        label(.2, y + .55, title, 12)
        for gpu, role in enumerate(roles):
            x = .25 + gpu * .95
            ax.add_patch(FancyBboxPatch((x, y - .2), .84, .5, boxstyle="round,pad=.02",
                                       facecolor=colors[role], edgecolor="white"))
            label(x + .42, y + .05, f"{gpu} {role}", 12, ha="center")
    label(2.05, 3.20, "训练确认释放＋推理排空休眠 → 环境才能进入", 11, color="#914e09")
    label(2.05, 2.10, "停止准入 → 等命令释放 → 训练恢复原卡", 11, color="#654392")
    label(.2, .85, "批次、更新顺序、训练卡数不变；首批 CPU 数据只接收一次。", 12)
    label(.2, .45, "成本计入归还等待和恢复；训练卡有 CUDA 残留，按保留预算核验。", 11)
    label(.2, .10, "图示接线边界：原生单训练卡；两种策略的性能须独立校准后比较。", 10)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-resource-ownership.{suffix}")
    plt.close(fig)
