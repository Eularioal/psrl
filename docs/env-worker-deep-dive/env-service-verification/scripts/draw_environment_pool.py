"""Draw the distinct warm count, host admission limit and GPU command limit."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
FONT.set_size(12)
fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
ax.set(xlim=(0, 800), ylim=(560, 0))
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
colors = {"idle": "#b9e3cc", "gpu": "#73a9e5", "wait": "#f6d389", "empty": "#f5f6f7"}


def text(x, y, content, size=12, color="#233448", ha="left"):
    ax.text(x, y, content, fontproperties=FONT, fontsize=size, color=color, ha=ha, va="top")


text(30, 17, "容器预热决定起点，准入预算决定能长到多大", 17)
text(30, 52, "教学配置：一个 unit 最多 16 个容器；同时执行最多 4 条 GPU 命令", 12)
stages = [
    (30, "① 启动：预热 4 个", ["idle"] * 4 + ["empty"] * 12, "已建 4 个，余下 12 个按需创建"),
    (289, "② 来了 8 个任务", ["gpu"] * 4 + ["wait"] * 4 + ["empty"] * 8, "复用 4 个，再新建 4 个"),
    (548, "③ 同时来了 20 个任务", ["gpu"] * 4 + ["wait"] * 12, "建到 16 个，另 4 个先等容器"),
]
for left, title, states, caption in stages:
    text(left, 100, title, 12)
    for i, state in enumerate(states):
        ax.add_patch(
            Rectangle(
                (left + i % 8 * 27, 137 + i // 8 * 36),
                22,
                27,
                facecolor=colors[state],
                edgecolor="#9ba9b7",
                linewidth=1,
                linestyle="--" if state == "empty" else "-",
            )
        )
    text(left, 213, caption, 10.5)
    text(left, 240, "容器保留 CPU / 主存预算", 11)
text(30, 279, "每个色块是一份容器槽位；方格数量 16 是上限，不是启动时必须创建的数量。", 11)
for x, state, label in [
    (30, "idle", "就绪空闲"),
    (215, "gpu", "执行 GPU 命令"),
    (435, "wait", "已持容器，等待 GPU"),
    (650, "empty", "尚未创建"),
]:
    ax.add_patch(Rectangle((x, 312), 17, 17, facecolor=colors[state], edgecolor="#9ba9b7"))
    text(x + 24, 311, label, 10.5)

ax.add_patch(
    FancyBboxPatch(
        (25, 354), 750, 175, boxstyle="round,pad=0.0,rounding_size=10", facecolor="#edf3f9", edgecolor="#b4c6d9"
    )
)
text(42, 368, "任务 A 完成后，同一容器交给任务 B", 14)
text(42, 403, "A 写结果 → 保存结果 → 确认进程 / GPU 已归还 → 清理 A 的状态 → B 进入", 12)
text(42, 437, "CPU / 主存租约：容器留在池中时持续计账；缩池删除成功后归还。", 12)
text(42, 469, "GPU 命令配额：每条命令重新准入、执行、归还；与预热数量分开。", 12)
text(42, 500, "创建 / 清理中的槽位计入上限；删除失败继续保留归属，等待重试。", 10.5)
text(30, 540, "机制示意：CPU / 主存不足时会更早到顶；当前接入为显式任务重置协议。", 10.5)
target = ROOT / "_static/img/environment-pool-capacity"
for suffix in (".png", ".svg"):
    fig.savefig(target.with_suffix(suffix))
plt.close(fig)
