"""Draw the common backend and released author GPU actions without a time estimate."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
COLORS = {"生成": "#91c8ee", "前向": "#b7c4d0", "训练": "#c4ace5", "环境": "#ffc68a"}


def main():
    fig, ax = plt.subplots(figsize=(8, 5.9), dpi=100)
    fig.patch.set_facecolor("#f6f8fc")
    ax.set(xlim=(0, 8), ylim=(0, 5.9))
    ax.axis("off")

    def label(x, y, value, size=11.5):
        ax.text(x, y, value, fontproperties=FONT, fontsize=size, color="#22354b")

    def bar(x, y, width, role, text=None):
        ax.add_patch(Rectangle((x, y), width, .36, facecolor=COLORS[role], edgecolor="white"))
        label(x + .09, y + .10, text or role, 10.5)

    label(.1, 5.55, "固定执行后端，保留作者怎样分卡与交接的决定", 15)
    label(.1, 5.15, "共同边界：8张GPU、相同模型和任务、8个复用容器")
    for i in range(8):
        bar(.12 + i * .97, 4.63, .88, "生成" if i < 4 else "环境", f"GPU {i}")
    label(.1, 4.28, "0～3：作者调度模型角色       4～7：固定环境池，逐命令借还")
    label(.1, 3.88, "RLinf：独立校准 → 作者搜索 → 真实采用选中的时间复用", 12)
    label(.1, 3.39, "GPU 0～3")
    for x, role in [(1.62, "生成"), (3.55, "前向"), (5.48, "训练")]:
        bar(x, 3.26, 1.86, role, role + "用四卡")
    label(.1, 2.88, "生成结束才切前向，再切训练；搜索也可选择分卡流水执行。", 11)
    label(.1, 2.48, "DynaRL：原生预处理、迁移、训练扩容与最终归还", 12)
    for y, gpu, segments in [
        (1.94, "GPU 0", [(1.62, 1.86, "生成"), (3.55, 3.79, "训练")]),
        (1.49, "GPU 1/2", [(1.62, 3.79, "生成"), (5.48, 1.86, "训练")]),
        (1.04, "GPU 3", [(1.62, 3.79, "前向"), (5.48, 1.86, "训练")]),
    ]:
        label(.1, y + .10, gpu)
        for x, width, role in segments:
            bar(x, y, width, role)
    label(.1, .68, "先借训练卡做生成；请求减少后迁移并归还，训练扩大用卡。", 11)
    label(.1, .32, "动作示意：宽度不表示耗时。环境四卡均不参与作者模型扩缩。", 10.5)
    fig.subplots_adjust(left=.015, right=.995, top=.995, bottom=.01)
    for suffix in ("png", "svg"):
        fig.savefig(ROOT / "_static/img" / f"author-gpu-backend-boundary.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
