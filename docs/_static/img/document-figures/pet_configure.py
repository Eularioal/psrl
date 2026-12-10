"""Draw the PET configure pipeline: who sends what, where it blocks, and the timeout chain.

Run directly to refresh pet-configure.png / .svg:

    python3 pet_configure.py

Numbers come from the 2026-12-08 measurements on the shared-network workspace:
configure with ``**/.venv`` never answered within 60 s, the same request with no
environment directories answered in 0.00 s, and ``pet find`` listed 191
environments in 2.8 s.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
FONT = Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf")

INK = "#203149"
MUTED = "#53677c"
COLORS = ["#3478c5", "#159b8d", "#d68b20", "#8764b8", "#c84f60"]
TINTS = ["#eaf2ff", "#e6f6f2", "#fff2db", "#f2edfb", "#fdecef"]

TITLE = "IDE 语言服务：PET configure 为什么卡住"
SUBTITLE = "扩展把「去哪里找 Python」交给一个独立进程；这个请求在返回前要先把通配走成真实目录。"


def setup():
    fm.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 100), ylim=(100, 0))
    ax.axis("off")
    return ax


def box(ax, x, y, width, height, text, color=0, size=20, bold=False, fill=True):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.5,rounding_size=1.6",
            facecolor=TINTS[color] if fill else "white",
            edgecolor=COLORS[color],
            linewidth=1.6,
        )
    )
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=INK,
        weight="bold" if bold else "normal",
        linespacing=1.5,
        path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
    )


def arrow(ax, start, end, color=0, text=None, size=19, style="-|>", offset=2.4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=26,
            linewidth=2.2,
            color=COLORS[color],
            shrinkA=0,
            shrinkB=0,
        )
    )
    if text:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + offset,
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=COLORS[color],
            weight="bold",
            path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
        )


def caption(ax, x, y, text, size=19, color=MUTED, bold=False):
    ax.text(x, y, text, ha="left", va="top", fontsize=size, color=color,
            weight="bold" if bold else "normal", linespacing=1.6)


def panel_title(ax, number, text):
    ax.text(0, 0, f"{number}", ha="left", va="top", fontsize=22, color=COLORS[0], weight="bold")
    ax.text(3.6, 1, text, ha="left", va="top", fontsize=22, color=INK, weight="bold")


def protocol(ax):
    """Panel 1: two processes and the frames they exchange."""
    panel_title(ax, "①", "谁在跟谁说话：不是 LSP，是一条 JSON-RPC 通道")

    box(ax, 0, 22, 27, 40, "扩展宿主 Node 进程\npython-envs 扩展\nextension.js", color=0)
    box(ax, 73, 22, 27, 40, "PET server 子进程\npython-env-tools/bin/pet\nRust，19 MB", color=1)

    arrow(ax, (28, 36), (72, 36), color=0, text="configure{ 4 个字段 }", offset=-8.0)
    arrow(ax, (72, 52), (28, 52), color=1, text='返回 {"result": null}', offset=8.0)

    caption(ax, 0, 70, "③ refresh 之后，PET 用 manager / environment 通知把 191 个环境逐条推回。")
    caption(ax, 0, 86, "Content-Length 分帧，方法名自定：initialize 直接回 Failed to find handler。")


def fields(ax):
    """Panel 2: what configure carries."""
    panel_title(ax, "②", "configure 带的四个字段，以及它们来自哪个设置")

    rows = [
        ("workspaceDirectories", "打开的工作区根目录"),
        ("environmentDirectories", "python-envs.workspaceSearchPaths 展开（默认 ./**/.venv）"),
        ("pipenv / poetry executable", "探测这两类环境管理器"),
        ("cacheDirectory", "globalStorage/…/pythonLocator 解释器缓存"),
    ]
    top = 22
    for index, (name, origin) in enumerate(rows):
        y = top + index * 15
        fill = index % 2 == 0
        if fill:
            ax.add_patch(Rectangle((0, y - 2), 100, 14, color="#f4f7fb", zorder=0))
        ax.text(1, y + 4, name, ha="left", va="center", fontsize=19, color=COLORS[index % 4], weight="bold")
        ax.text(38, y + 4, "←", ha="center", va="center", fontsize=19, color=MUTED)
        ax.text(41, y + 4, origin, ha="left", va="center", fontsize=19, color=INK)

    caption(ax, 0, 86, "响应只有 result: null，表示「配置收到了」；环境数据由随后的 refresh 推回，不在这个请求里。")


def blocking(ax):
    """Panel 3: the wildcard has to be walked before configure can answer."""
    panel_title(ax, "③", "卡点：返回之前，必须先把 **/.venv 走成真实目录")

    box(ax, 0, 30, 26, 24, "lw/\n（网络盘工作区）", color=0, size=19)
    children = ["models", "benchmark-sources", "datasets", "psrl/docs", "…"]
    for index, name in enumerate(children):
        y = 10 + index * 11
        ax.add_patch(Rectangle((30, y), 22, 7.5, color=TINTS[2], ec=COLORS[2], lw=1.2))
        ax.text(41, y + 3.8, name, ha="center", va="center", fontsize=18, color=INK)
        arrow(ax, (27, 42), (29.5, y + 3.8), color=2, style="-|>")

    caption(ax, 30, 64, "递归 find . -name .venv：40 秒仍未结束", size=19, color=COLORS[4], bold=True)

    # 时间预算条
    ax.add_patch(Rectangle((58, 22), 40, 9, color="#e8eef6", ec=COLORS[0], lw=1.4))
    ax.text(78, 26.5, "扩展侧上限 30 秒", ha="center", va="center", fontsize=18, color=COLORS[0])

    ax.add_patch(Rectangle((58, 40), 40, 9, color="#fdecef", ec=COLORS[4], lw=1.4))
    ax.add_patch(Rectangle((58, 40), 40, 9, color=COLORS[4], alpha=0.35))
    ax.text(78, 44.5, "实测 > 60 秒仍无响应", ha="center", va="center", fontsize=18, color="#8e2f3b")

    caption(ax, 58, 56, "configure 是同步的：通配走不完就不返回。", size=19, color=MUTED)


def timeline(ax):
    """Panel 4: timeout chain and the measured before/after."""
    panel_title(ax, "④", "三次超时后放弃，以及清空目录后立刻返回")

    steps = ["configure", "30 秒超时", "杀进程重启", "重试 1/3 → 3/3", "PET failed"]
    colors = [0, 4, 4, 2, 4]
    for index, (text, color) in enumerate(zip(steps, colors, strict=True)):
        x = index * 20
        box(ax, x, 14, 16, 12, text, color=color, size=18)
        if index < len(steps) - 1:
            arrow(ax, (x + 16.6, 20), (x + 19.2, 20), color=3, style="-|>")

    # 修复前后对比
    pairs = [("修复前：带 **/.venv", 92, COLORS[4], "> 60 秒无响应"),
             ("修复后：目录清空", 6, COLORS[1], "0.00 秒返回 null")]
    for index, (label, width, color, value) in enumerate(pairs):
        y = 44 + index * 16
        ax.text(0, y + 5, label, ha="left", va="center", fontsize=19, color=INK)
        ax.add_patch(Rectangle((34, y), width * 0.62, 9, color=color, alpha=0.35, ec=color, lw=1.4))
        ax.text(34 + width * 0.62 + 2, y + 4.5, value, ha="left", va="center", fontsize=18, color=color, weight="bold")

    caption(ax, 0, 86, "修复动作只有一行：python-envs.workspaceSearchPaths = []　  全局发现：191 个环境 / 2.8 秒")


def main():
    setup()
    fig = plt.figure(figsize=(16, 22), facecolor="white")

    head = axes(fig, (0.04, 0.945, 0.92, 0.045))
    head.text(0, 0, TITLE, ha="left", va="top", fontsize=27, color=INK, weight="bold")
    head.text(0, 46, SUBTITLE, ha="left", va="top", fontsize=20, color=MUTED)

    for function, y in ((protocol, 0.775), (fields, 0.60), (blocking, 0.425), (timeline, 0.25)):
        function(axes(fig, (0.04, y, 0.92, 0.15)))

    foot = axes(fig, (0.04, 0.06, 0.92, 0.12))
    foot.add_patch(
        FancyBboxPatch((0, 0), 100, 52, boxstyle="round,pad=0.5,rounding_size=1.6",
                       facecolor=TINTS[1], edgecolor=COLORS[1], linewidth=1.6)
    )
    foot.text(2, 12, "结论：把 environmentDirectories 清空，configure 立刻返回；PET 自己的 conda 发现只需 2.8 秒。",
              ha="left", va="center", fontsize=20, color=COLORS[1], weight="bold")
    foot.text(2, 28, "数据来自 2026-12-08 本机实测（网络盘工作区，python-envs 1.20.1 / PET 0.1.0）。",
              ha="left", va="center", fontsize=18, color=MUTED)
    foot.text(2, 41, "工作区规模与文件系统会改变耗时，30 秒为扩展侧固定上限。",
              ha="left", va="center", fontsize=18, color=MUTED)

    fig.savefig(ROOT / "pet-configure.png", dpi=120)
    fig.savefig(ROOT / "pet-configure.svg")
    plt.close(fig)
    print("wrote pet-configure.png / pet-configure.svg")


if __name__ == "__main__":
    main()
