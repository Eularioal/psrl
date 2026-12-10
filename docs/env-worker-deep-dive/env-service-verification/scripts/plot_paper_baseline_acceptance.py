"""Draw the paper planner example and measured request priority evidence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch


def rollout_comparison_results(receipt):
    """Plot completed same-round timings with explicit execution and lifecycle boundaries."""
    data = json.loads(Path(receipt).read_text())
    if not data["accepted"] or data["steps"] != 2 or len(data["rows"]) != 5:
        raise ValueError("The short comparison requires all five accepted two-step arms.")
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    labels = ["Episode 静态", "Command 静态", "RLinf 适配", "DynaRL 适配", "完整方案"]
    active = [sum(row["step_rollout_ready_to_update_s"]) for row in data["rows"]]
    totals = [row["total_s"] for row in data["rows"]]
    other = [total - duration for total, duration in zip(totals, active)]
    fig, ax = plt.subplots(figsize=(8, 4.9), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.barh(range(5), active, color="#3b82b6", label="两步 rollout＋训练执行")
    ax.barh(range(5), other, left=active, color="#f0bd68", label="其余启动、同步及收尾")
    ax.set_yticks(range(5), labels, fontproperties=font, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 590)
    ax.set_xlabel("入口至物理清理时间（秒，越短越好）", fontproperties=font, fontsize=12)
    ax.tick_params(axis="x", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    for index, total in enumerate(totals):
        ax.text(total + 7, index, f"{total:.2f}", va="center", fontsize=12)
    ax.legend(prop=font, loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False)
    fig.text(.03, .95, "两步五组已通过：完整方案全程最短", fontproperties=font, fontsize=17)
    fig.text(.03, .88, "1.5B · 8×H20 · CIFAR/COCO · 每组64轨迹/128命令 · 各一次", fontproperties=font, fontsize=11)
    fig.text(.03, .12, "完整方案比 DynaRL 少7.64%，比 Command 少18.40%。", fontproperties=font, fontsize=12)
    fig.text(.03, .06, "Episode按轨迹建删容器，其余复用8个。共同Docker准备不计入。", fontproperties=font, fontsize=11)
    fig.subplots_adjust(left=.23, right=.97, top=.75, bottom=.28)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-policy-short-results.{suffix}")
    plt.close(fig)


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
    """Show feasible resource reversal and the independent lifetime of host leases."""
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.8))
    ax.axis("off")

    def label(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    colors = {"训练": "#d5c3ee", "生成": "#acd6f6", "环境": "#ffd19e", "前向": "#d2d9df"}
    label(.2, 5.53, "同一八卡池：环境卡也能转为生成卡", 16)
    label(.2, 5.12, "实现布局示意：固定训练并行配置，GPU 3 始终做前向。", 12)
    rows = [
        (4.25, "① 初始分区：2 生成、4 环境", ["训练", "生成", "生成", "前向", "环境", "环境", "环境", "环境"]),
        (3.20, "② 训练已释放：RLinf 循环均分为 4 生成、3 环境",
         ["环境", "生成", "生成", "前向", "生成", "生成", "环境", "环境"]),
        (2.15, "③ DynaRL 可选上界：6 生成、1 环境（非实测决策）",
         ["环境", "生成", "生成", "前向", "生成", "生成", "生成", "生成"]),
        (1.10, "④ 训练召回 0：先把 7 交还环境，保留任务进展空间",
         ["训练", "生成", "生成", "前向", "生成", "生成", "生成", "环境"]),
    ]
    for y, title, roles in rows:
        label(.2, y + .51, title, 12)
        for gpu, role in enumerate(roles):
            x = .25 + gpu * .95
            ax.add_patch(FancyBboxPatch((x, y - .12), .84, .45, boxstyle="round,pad=.02",
                                       facecolor=colors[role], edgecolor="white"))
            label(x + .42, y + .10, f"{gpu} {role}", 12, ha="center")
    label(.2, .50, "每次转卡：关闭新准入 → 结束或迁移旧请求 → 核实释放 → 开放。", 12)
    label(.2, .16, "6 个生成端点预先创建；休眠端点保留 CPU 状态和少量 CUDA 上下文。", 11)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-resource-ownership.{suffix}")
    plt.close(fig)


def shared_host_admission():
    """Explain why all model controlled pools still need independently charged CPU hosts."""
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=100)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.5))
    ax.axis("off")

    def label(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def box(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.035", facecolor=color, edgecolor="none"))

    label(.2, 5.2, "容器有地方住，与命令有 GPU 可用，是两次准入", 16)
    label(.2, 4.76, "场景：所有 GPU 均受模型控制门管理，环境请求 A 需要 2 CPU、8 GiB。", 11)
    box(.2, 3.75, 7.55, .65, "#f9d4d2")
    label(.35, 4.10, "旧筛选：看到共享 GPU 标签就排除宿主 → A 连容器都建不了。", 12)
    label(.25, 3.40, "① A 的容器留在同一节点，宿主资源持续记账", 12)
    box(.25, 2.34, 2.0, .77, "#c9ead9")
    label(1.25, 2.74, "容器 A / checkpoint", 11, ha="center")
    for index in range(2):
        box(2.65 + index * .68, 2.34, .55, .77, "#8bcdb0")
        label(2.93 + index * .68, 2.74, "CPU", 10, ha="center")
    for index in range(8):
        box(4.35 + index * .40, 2.34, .34, .77, "#b4dfc9")
    label(5.95, 2.74, "A 的 8 GiB 主存", 11, ha="center")
    label(.25, 1.95, "② GPU 访问逐条获准；换卡只移动设备预算", 12)
    box(.25, .93, 2.0, .67, "#acd6f6")
    label(1.25, 1.27, "GPU 4：模型恢复", 11, ha="center")
    box(2.65, .93, 2.15, .67, "#c9ead9")
    label(3.73, 1.27, "A 的下一条命令", 11, ha="center")
    box(5.45, .93, 2.25, .67, "#ffd19e")
    label(6.58, 1.27, "GPU 0：已借给环境", 11, ha="center")
    ax.annotate("", xy=(5.38, 1.27), xytext=(4.85, 1.27),
                arrowprops=dict(arrowstyle="->", lw=2, color="#ba762b"))
    label(.2, .56, "修复保留独立宿主优先；控制门未绑定或清理未确认时仍等待。", 12)
    label(.2, .20, "CPU 回归：旧版拒绝；新版绑定后通过且 gpu_active=false。实机另验。", 11)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-shared-host-admission.{suffix}")
    plt.close(fig)


def local_rendezvous():
    """Explain the observed port collision and isolated process-group rendezvous files."""
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=100)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.5))
    ax.axis("off")

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def box(x, y, width, height, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.025",
                                   facecolor=color, edgecolor="none"))

    text(.2, 5.18, "初始化会合：查询到空闲端口，还没有获得端口所有权", 15)
    text(.2, 4.78, "① 旧路径的可复现竞争：同一 TCP 端口，两个进程", 12)
    for x, label in ((1.75, "查询"), (4.05, "间隔内被占"), (6.5, "真正监听")):
        text(x, 4.36, label, 12, ha="center")
    ax.annotate("", xy=(7.5, 4.08), xytext=(1.05, 4.08),
                arrowprops=dict(arrowstyle="->", color="#62758b", lw=2))
    text(.2, 3.65, "副本 A", 12)
    box(1.15, 3.35, 1.65, .58, "#ccebdc")
    text(1.98, 3.65, "端口 P 空闲", 12, ha="center")
    box(5.35, 3.35, 2.35, .58, "#f6cecb")
    text(6.53, 3.65, "A 监听 P → 失败", 12, ha="center")
    text(.2, 2.94, "竞争者", 12)
    box(3.05, 2.64, 2.0, .58, "#ffd7a8")
    text(4.05, 2.94, "已占用端口 P", 12, ha="center")
    text(.2, 2.27, "② 新路径：每个副本独立文件，参与进程通过该文件会合", 12)
    for x, group, total, color in ((.3, "A", "3", "#c5def5"), (4.25, "B", "203", "#ccebdc")):
        box(x, .64, 3.4, 1.22, color)
        text(x + .16, 1.59, f"独立目录 / {group}/store", 12)
        text(x + .16, 1.17, "rank 0  ⇄  文件  ⇄  rank 1", 11)
        text(x + .16, .83, f"CPU 通信结果：两进程均得到 {total}", 11)
    text(.2, .27, "CPU 与 8 组 GPU 运行通过；修复针对单机初始化，跨节点需另设会合方式。", 10.5)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-local-rendezvous.{suffix}")
    plt.close(fig)


def preparation_host():
    """Show why local preparation assets and remote GPU execution have separate owners."""
    root = Path(__file__).resolve().parents[3]
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=100)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set(xlim=(0, 8), ylim=(0, 5.2))
    ax.axis("off")

    def text(x, y, value, size=12, **kwargs):
        ax.text(x, y, value, fontproperties=font, fontsize=size, va="center", **kwargs)

    def box(x, y, width, height, color, edge="none"):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.025",
                                   facecolor=color, edgecolor=edge))

    text(.2, 4.93, "本地 /tmp 属于各自机器，写相同路径不会共享文件", 15)
    for x, title, color in ((.2, "准备机 A：只运行 CPU 监督", "#d5ebdd"),
                            (4.3, "执行机 B：运行 GPU 作业", "#d9e7f6")):
        box(x, 2.25, 3.45, 2.22, color)
        text(x + .17, 4.16, title, 12)
    box(.43, 2.82, 2.98, .90, "#ffffff")
    text(.60, 3.43, "/tmp/作者仓库：存在", 12)
    text(.60, 3.04, "校验固定提交 → 冻结源码", 11)
    box(4.53, 2.82, 2.98, .90, "#fff2ed", "#e4a79a")
    text(4.70, 3.43, "/tmp/作者仓库：缺失", 12)
    text(4.70, 3.04, "只有运行依赖，不能打包作者源码", 10.5)
    text(.43, 2.53, "新路径：先检查本机准备依赖", 11)
    text(4.53, 2.53, "旧错误：在 B 上继续做准备", 11)
    box(1.10, .48, 5.80, 1.13, "#fff0c7")
    text(4, 1.32, "共享存储：本轮冻结源码、校准画像、结果", 12, ha="center")
    text(4, .82, "A 写入准备产物  ｜  B 读取执行、写回结果", 11, ha="center")
    ax.annotate("", xy=(2.05, 1.65), xytext=(2.05, 2.17),
                arrowprops=dict(arrowstyle="->", color="#458363", lw=2))
    ax.annotate("", xy=(5.95, 2.17), xytext=(5.95, 1.65),
                arrowprops=dict(arrowstyle="<->", color="#477ba4", lw=2))
    text(.20, .16, "已完成的 7 组校准继续复用；本次修复改变准备位置和预检，不改变 GPU 调度。", 10.5)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for suffix in ("png", "svg"):
        fig.savefig(root / f"_static/img/rollout-preparation-host.{suffix}")
    plt.close(fig)
