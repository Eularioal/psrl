"""Draw the author component roles and the aligned Science comparison boundary."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "docs/_static/img"
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
COLORS = dict(agent="#eef0fa", model="#daf0e0", tool="#ffebce", train="#eee0f5", channel="#dcecf9")


def text(ax, x, y, value, size=12, **kwargs):
    ax.text(x, y, value, fontproperties=FONT, fontsize=size, va="center", ha="center", **kwargs)


def box(ax, x, y, width, height, color, label=None, size=12):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=.025", facecolor=color, edgecolor="#778391", linewidth=1
        )
    )
    if label:
        text(ax, x + width / 2, y + height / 2, label, size)


def arrow(ax, start, end, color="#526171"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.3))


def queue(ax, x, y, title, direction="right"):
    text(ax, x + 0.8, y + 0.43, title, 10)
    for i, item in enumerate(("A", "B", "C")):
        box(ax, x + 0.1 + i * 0.48, y, 0.42, 0.3, COLORS["channel"], item, 9)
    if direction == "right":
        arrow(ax, (x - 0.35, y + 0.15), (x + 0.08, y + 0.15))
        arrow(ax, (x + 1.52, y + 0.15), (x + 2.85, y + 0.15))
    else:
        arrow(ax, (x + 0.08, y + 0.15), (x - 0.35, y + 0.15))
        arrow(ax, (x + 2.85, y + 0.15), (x + 1.52, y + 0.15))


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, 8), ylim=(0, 5.6))
    ax.axis("off")
    text(ax, 4, 5.35, title, 15, weight="bold")
    text(ax, 4, 4.98, subtitle, 10)
    return fig, ax


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(OUTPUT / f"{name}.{extension}", facecolor="white")
    plt.close(fig)


def framework():
    fig, ax = canvas(
        "RLinf 中的 Channel 与 ToolWorker", "依据作者 AgentRunner 源码绘制。A、B、C 是并发轨迹，方块表示排队消息。"
    )
    box(ax, 0.3, 1.65, 2.15, 3, COLORS["agent"])
    text(ax, 1.38, 4.31, "AgentLoop", 14)
    text(
        ax,
        1.38,
        3.60,
        "轨迹 A 的对话状态\n1. 模型选择学习率\n2. 工具训练并写文件\n3. 模型继续规划\n4. 工具读文件评分",
        11,
    )
    text(ax, 1.38, 2.30, "B、C 各有自己的\n对话和任务产物", 11)
    box(ax, 5.65, 3.15, 2.05, 1.5, COLORS["model"])
    text(ax, 6.67, 4.30, "Rollout worker", 12)
    text(ax, 6.67, 3.89, "生成模型回复", 11)
    for i in range(3):
        box(ax, 5.9 + i * 0.5, 3.30, 0.43, 0.3, "#a5d6b4", f"G{i + 2}", 9)
    queue(ax, 2.8, 4.08, "生成请求 Channel")
    queue(ax, 2.8, 3.33, "生成结果 Channel", "left")
    box(ax, 5.65, 1.65, 2.05, 1.24, COLORS["tool"])
    text(ax, 6.67, 2.58, "ToolWorker", 12)
    text(ax, 6.67, 2.12, "取工具请求并执行\n返回输出或评分", 11)
    queue(ax, 2.8, 2.48, "工具请求 Channel")
    queue(ax, 2.8, 1.71, "工具结果 Channel", "left")
    box(ax, 0.4, 0.96, 2.05, 0.43, COLORS["channel"], "Rollout Channel", 11)
    arrow(ax, (1.4, 1.65), (1.4, 1.40))
    arrow(ax, (1.4, 0.96), (1.4, 0.74))
    box(ax, 0.3, 0.18, 7.4, 0.54, COLORS["train"], "轨迹与奖励  →  Actor 策略更新  →  权重同步到 Rollout", 12)
    text(ax, 5.1, 1.15, "Runner 组织每步与组件生命周期", 11)
    save(fig, "rlinf-channel-toolworker")


def boundary():
    fig, ax = canvas(
        "本轮只替换环境调度路径", "当前五组 GPU bench 的接入设计。三组固定池与两组动态方案共用训练和任务协议。"
    )
    for i in range(8):
        color = COLORS["train"] if i < 2 else COLORS["model"] if i < 5 else COLORS["tool"]
        box(ax, 0.35 + i * 0.93, 4.14, 0.75, 0.58, color, f"GPU {i}", 11)
    text(ax, 1.18, 3.9, "策略训练", 11)
    text(ax, 3.51, 3.9, "模型推理", 11)
    text(ax, 6.3, 3.9, "初始环境池", 11)
    box(ax, 0.35, 3.10, 7.25, 0.52, "#eff3f6", "共同部分  PSRL / Qwen3-8B / Science 命令 / 数据与奖励", 12)
    box(ax, 0.35, 1.50, 3.4, 1.32, COLORS["agent"])
    text(ax, 2.05, 2.52, "Env 路径", 13)
    text(ax, 2.05, 1.98, "Episode / Command 静态池\n原完整方案 / 历史峰值完整方案", 11)
    box(ax, 4.20, 1.50, 3.4, 1.32, COLORS["tool"])
    text(ax, 5.90, 2.52, "RLinf 独立工具路径", 13)
    text(ax, 5.90, 1.98, "作者 Channel + ToolWorker + 放置\n固定 3 卡，每卡 4 个执行槽位", 11)
    arrow(ax, (2.05, 3.10), (2.05, 2.84))
    arrow(ax, (5.90, 3.10), (5.90, 2.84))
    for x in (2.05, 5.90):
        arrow(ax, (x, 1.50), (x, 1.23))
    box(ax, 0.35, 0.63, 7.25, 0.58, "#f4eee5", "同一 Harbor / Docker  容器在首次回复后创建，最后回复后销毁", 11)
    text(ax, 4, 0.29, "计时包含初始化、GPU 排队、工具计算、模型交互、策略更新与物理清理。", 10)
    save(fig, "rlinf-aligned-bench-boundary")


if __name__ == "__main__":
    framework()
    boundary()
