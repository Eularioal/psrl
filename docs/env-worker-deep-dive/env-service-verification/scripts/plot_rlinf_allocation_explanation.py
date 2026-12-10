"""Draw the local RLinf allocation and a clearly labeled command-queue example.

Run from the repository root with the project Python environment; no GPU required.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[3]
font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
fig.patch.set_facecolor("#f5f8fc")
ax.set(xlim=(0, 8), ylim=(0, 5.6))
ax.axis("off")
def label(x, y, value, size=12):
    ax.text(x, y, value, fontproperties=font, fontsize=size, color="#24364c")
label(.1, 5.27, "逐命令归还与分卡比例：两个不同的调度决定", 16)
label(.1, 4.85, "r7实际配置：8张H20，每环境卡同时准入1条命令", 12)
colors = {"训练": "#cab6e4", "生成": "#9ad0ee", "前向": "#ced6dd", "环境": "#ffd29d"}
rows = [("静态池：1训练＋2生成＋1前向＋4环境", ["训练", "生成", "生成", "前向"]+["环境"]*4, 3.81),
        ("RLinf本地适配，训练卡借出：4生成＋1前向＋3环境", ["环境", "生成", "生成", "前向", "生成", "生成", "环境", "环境"], 2.78)]
for title, roles, y in rows:
    label(.1, y+.62, title, 11.5)
    for i, role in enumerate(roles):
        ax.add_patch(Rectangle((.12+i*.97, y), .87, .48, color=colors[role]))
        label(.21+i*.97, y+.17, str(i)+" "+role, 11)
label(.1, 2.38, "RLinf组640条命令均逐条归还；归还后仍只供3张环境卡周转。", 11)
label(.1, 1.94, "教学例：A、B、C、D同时就绪，每条占卡10秒，无其他开销", 11.5)
for y, title, segments in [(1.19, "4张环境卡", [(0,10,"A B C D", "#a5d6c5")]),
                            (.51, "3张环境卡", [(0,10,"A B C", "#a5d6c5"),(10,20,"D", "#f3ba86")])]:
    label(.1,y+.15,title,12)
    for start,end,text,color in segments:
        ax.add_patch(Rectangle((2+start*.27,y), (end-start)*.27, .42,color=color))
        label(2+start*.27+.18,y+.14,text,11)
for sec in [0,10,20]:
    label(1.98+sec*.27,.16,str(sec)+"秒",10.5)
fig.subplots_adjust(left=.015,right=.995,top=.995,bottom=.01)
for suffix in ("png","svg"):
    fig.savefig(root/'_static/img'/f'rlinf-command-allocation.{suffix}')
plt.close(fig)
