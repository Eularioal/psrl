"""Explain Ray ownership, training data contracts, and gradient scaling."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[4] / "docs/_static/img"
FONT = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")


def canvas(title):
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 8), ylim=(0, 5.6))
    ax.axis("off")
    label(ax, .25, 5.27, title, 16)
    return fig, ax


def label(ax, x, y, value, size=12, **kwargs):
    ax.text(x, y, value, fontproperties=FONT, fontsize=size, va="center", **kwargs)


def box(ax, x, y, w, h, color, text):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.04",
                               facecolor=color, edgecolor="#667c91"))
    label(ax, x + w / 2, y + h / 2, text, ha="center")


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#506479"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


def reward_contract():
    fig, ax = canvas("评分数值正确，为什么训练仍会报错？")
    label(ax, .25, 4.85, "教学例：轨迹 A 得 0.25，轨迹 B 得 0.50；分数相同，容器类型有别。", 11)
    box(ax, .3, 3.55, 2.8, .95, "#ffdfae", "工具返回 Python 列表\n[0.25, 0.50]")
    box(ax, 4.2, 3.55, 3.45, .95, "#dceefa", "Megatron 批次入口\n要求 .numel()、.to(device)")
    arrow(ax, (3.15, 4.02), (4.12, 4.02))
    label(ax, 3.63, 4.32, "旧接线", 11, ha="center")
    label(ax, 4.3, 3.27, "列表没有这些方法 → 转换批次时退出", 11, color="#a32121")
    box(ax, .3, 2.28, 2.8, .75, "#dff0d8", "新接线：float32 张量\nshape = [2]，numel() = 2")
    arrow(ax, (1.7, 3.49), (1.7, 3.10))
    arrow(ax, (3.15, 2.68), (4.12, 2.68))
    box(ax, 4.2, 2.28, 3.45, .75, "#dff0d8", "CPU 先验收真实作者接口\n合并 → 拆分 → 训练批次")
    label(ax, .3, 1.87, "同一条轨迹 A：工具反馈也要进入上下文，但只对模型生成算策略损失。", 11)
    for i, (text, color) in enumerate([("模型 token\nmask = 1", "#dceefa"),
                                      ("工具反馈\nmask = 0", "#ffdfae"),
                                      ("模型 token\nmask = 1", "#dceefa")]):
        box(ax, .4 + 2.5 * i, .79, 2.18, .72, color, text)
    label(ax, .3, .35, "回归同时检查分数、形状与 mask；避免数据能传过去，却改变训练含义。", 11)
    save(fig, "science-reward-contract")


def runtime_and_scaling():
    fig, ax = canvas("两个独立检查：谁管理集群？训练是否真的更新？")
    label(ax, .25, 4.81, "① 工具服务的进程职责：每个进程只有一条明确的 Ray 初始化路径", 12)
    box(ax, .3, 3.71, 3.0, .75, "#dceefa", "集群拥有者进程\n启动专属 Ray，负责最终关闭")
    box(ax, 4.5, 3.71, 3.15, .75, "#dff0d8", "工具服务子进程\nRLinf Cluster 初始化客户端")
    arrow(ax, (3.35, 4.10), (4.43, 4.10))
    label(ax, 3.9, 3.48, "传递明确地址 RAY_ADDRESS", 11, ha="center")
    label(ax, .3, 3.05, "旧接线在同一进程先 ray.init，再建 RLinf Cluster，触发作者的初始化保护。", 11)
    label(ax, .25, 2.58, "② FP16 缩放的教学算例：假设某个梯度分量为 2", 12)
    box(ax, .3, 1.36, 3.25, .82, "#ffe4df", "乘 65536 → 131072\n超过 FP16 最大有限值 65504")
    box(ax, 4.25, 1.36, 3.4, .82, "#dff0d8", "乘 1 → 2\n此分量处于表示范围内")
    label(ax, .3, 1.04, "原理：先放大梯度以保留小数，再在更新前除回倍率；放大过多可能溢出。", 11)
    label(ax, .3, .66, "历史已观察到：NaN 梯度、更新跳过。倍率过大是候选原因，按实际更新验收。", 11)
    label(ax, .3, .28, "验收逐步记录：有限梯度＋更新成功；零梯度仍可能是合法的同奖励批次。", 11)
    save(fig, "science-runtime-and-scaling")


if __name__ == "__main__":
    reward_contract()
    runtime_and_scaling()
