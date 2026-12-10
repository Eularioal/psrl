"""Draw the declared scheduling scope and task diversity of the common comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
OUT = Path(__file__).resolve().parents[3] / "_static/img"


def main():
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    ax.set(xlim=(0, 8), ylim=(0, 5.8))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def label(x, y, text, size=12, **kw):
        ax.text(x, y, text, fontproperties=FONT, fontsize=size, **kw)

    label(.25, 5.42, "多样任务四组对照：相同工作，比较资源如何分配", 17)
    label(.25, 5.03, "8 张 H20，1.5B 策略模型，2／10 策略步，每卡环境准入上限 2。")
    for y, title, colors in [
        (3.83, "RLinf：作者动态训推调度", ["#91b8dc"] * 4 + ["#8bc5ac"] * 4),
        (2.49, "完整 Env：固定训练＋环境借还", ["#91b8dc", "#f0c278", "#f0c278", "#91b8dc"]
         + ["#8bc5ac"] * 4),
    ]:
        label(.25, y + .63, title, 13)
        for i, color in enumerate(colors):
            x = .3 + i * .94
            ax.add_patch(Rectangle((x, y), .82, .45, facecolor=color, edgecolor="white"))
            label(x + .41, y + .225, f"GPU {i}", 11, ha="center", va="center")
    label(.3, 3.46, "0～3：迁移 rollout、调整训练规模", 11)
    label(4.08, 3.46, "4～7：固定 Science 工具卡池", 11)
    label(.3, 2.12, "0 训练，1／2 推理可共享或借出，3 重算", 11)
    label(4.82, 2.12, "4～7：独立环境卡", 11)
    label(.25, 1.69, "另两组：Episode 静态持卡、Command 静态逐命令借还，角色分区固定。", 11)
    label(.25, 1.28, "纯语言：FineWeb 字节语言模型＋MNLI 的 BERT 分类头", 12)
    label(.25, .88, "跨模态混合：再加入 CIFAR 图像分类＋COCO 图像描述", 12)
    label(.25, .48, "新增预热／CPU 分阶段／Env 生成迁移均关闭，RLinf 原生迁移保留。", 11)
    label(.25, .12, "图示为实验配置。任务采用真实数据的小规模协议，工具适配与兼容补丁单列。", 10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"science-diversity-protocol.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
