"""Render native scheduling scope and the separate trajectory container lifecycle."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[3]
target = root / "_static/img/native-dynarl-boundary"
font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
plt.rcParams["svg.fonttype"] = "none"
fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)
ax.set(xlim=(0, 10), ylim=(0, 10))
ax.axis("off")


def text(x, y, label, size=12, **kwargs):
    ax.text(x, y, label, fontproperties=font, fontsize=size, va="center", **kwargs)


text(.1, 9.65, "原生分卡与容器复用：两项能力分开比较", 16, weight="bold")
text(.1, 8.9, "① 原生 RLinf 执行动作：推理释放的卡交给训练", 13)
colors = {"训练": "#f8b95c", "推理": "#80b2ec", "前向": "#ba9de0", "环境": "#8ad1b0"}
before = ["训练", "推理", "推理", "前向", "环境", "环境", "环境", "环境"]
after = ["训练", "训练", "推理", "前向", "环境", "环境", "环境", "环境"]
for y, title, roles in [(7.75, "分卡前", before), (6.55, "分卡后", after)]:
    text(.05, y, title)
    for index, role in enumerate(roles):
        x = 1.25 + index * 1.07
        ax.add_patch(Rectangle((x, y-.42), .96, .85, facecolor=colors[role], edgecolor="white"))
        text(x+.48, y+.13, role, 11, ha="center")
        text(x+.48, y-.18, f"GPU {index}", 10, ha="center")
ax.annotate("", xy=(2.8, 7.04), xytext=(2.8, 7.28), arrowprops={"arrowstyle": "->", "lw": 2})
text(1.25, 5.65, "示意：推理 2→1 卡，训练 1→2 卡；四张环境卡保持固定。", 11)
text(.1, 4.85, "② 顺序执行轨迹 A、B：只比较容器寿命", 13)
text(.05, 3.8, "r3 校准\n关闭复用", 11)
for x, label, color in [(1.65, "新容器 A", "#8ad1b0"), (5.8, "新容器 B", "#80b2ec")]:
    ax.add_patch(Rectangle((x, 3.2), 3.6, 1.0, facecolor=color, edgecolor="#334155"))
    text(x+1.8, 3.88, label, 11, ha="center")
    text(x+1.8, 3.5, "训练 → 验证 → 最终回复 → 删除", 10, ha="center")
text(.05, 2.2, "此前 RLinf\nScience 接入", 11)
ax.add_patch(Rectangle((1.65, 1.65), 7.75, 1.05, facecolor="#fff3d7", edgecolor="#ba7c19", lw=2))
text(3.1, 2.18, "容器 C 执行 A", 11, ha="center")
text(5.4, 2.18, "任务目录切换", 10, ha="center")
text(7.8, 2.18, "容器 C 执行 B", 11, ha="center")
text(.1, .9, "保留轨迹内文件状态；跨轨迹复用单列收益。GPU 持有另行统计。", 11)
text(.1, .28, "教学示意。驻留工具池由本地 Science 适配提供，作者接口未规定逐轨迹建删。", 10)
fig.subplots_adjust(left=.03, right=.99, top=.98, bottom=.02)
fig.savefig(target.with_suffix(".png"))
fig.savefig(target.with_suffix(".svg"))
svg = target.with_suffix(".svg")
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
plt.close(fig)
