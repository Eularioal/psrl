"""Render five source walkthrough figures for the Env code guide."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUTPUT = Path(__file__).resolve().parents[3] / "_static" / "img"
INK = "#20384e"
SECONDARY = "#425b70"
LINE = "#668198"
BLUE = "#d5e7fa"
GREEN = "#d3ecdf"
GREEN_DARK = "#1c715b"
GOLD = "#f5e3b7"
GOLD_DARK = "#936322"
VIOLET = "#e9dff4"
GRAY = "#e9eef2"
RED = "#f8dfd9"


def canvas(height, title, subtitle):
    """Use device independent coordinates that match the screen edition."""
    figure = plt.figure(figsize=(8, height / 100), dpi=100, facecolor="white")
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, 800), ylim=(height, 0))
    axis.axis("off")
    label(axis, 25, 32, title, size=17)
    label(axis, 25, 61, subtitle, size=11, color=SECONDARY)
    return figure, axis


def label(axis, x, y, text, *, size=11.5, color=INK, center=False):
    axis.text(x, y, text, fontsize=size, color=color, va="center", ha="center" if center else "left")


def panel(axis, x, y, width, height, fill, title, detail):
    axis.add_patch(
        FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=9", facecolor=fill, edgecolor="none")
    )
    label(axis, x + 13, y + 20, title, size=12)
    label(axis, x + 13, y + 44, detail, size=11)


def bar(axis, x, y, width, height, fill, text=""):
    axis.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor="white", linewidth=0.7))
    if text:
        label(axis, x + width / 2, y + height / 2, text, center=True)


def arrow(axis, start, end):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=LINE, linewidth=1.2))


def save(figure, name):
    figure.savefig(OUTPUT / f"env-code-{name}.png")
    svg = OUTPUT / f"env-code-{name}.svg"
    figure.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(figure)


def flow():
    """Trace one Science trajectory through the model and environment paths."""
    figure, axis = canvas(
        486, "一条 Science 轨迹怎样调用环境代码", "教学场景中，A 在节点 N 适配模型，再问模型，然后执行评分。"
    )
    panel(axis, 25, 88, 204, 62, VIOLET, "Trainer", "从配置建立 EnvRouter")
    panel(axis, 274, 88, 225, 62, VIOLET, "AgentLoopManager", "按题目组和容量选 worker")
    panel(axis, 546, 88, 229, 62, VIOLET, "节点 N 的 Agent worker", "执行轨迹 A")
    arrow(axis, (229, 118), (274, 118))
    arrow(axis, (499, 118), (546, 118))

    panel(axis, 25, 183, 342, 63, BLUE, "模型请求经过 SMG 和 vLLM", "返回策略模型回复")
    panel(axis, 432, 183, 343, 63, GREEN, "工具请求进入 Harbor runner", "申请会话租约并绑定提供者")
    axis.plot((194, 660, 660), (170, 170, 150), color=LINE, lw=1.2)
    arrow(axis, (194, 170), (194, 183))
    arrow(axis, (603, 170), (603, 183))

    panel(axis, 25, 283, 342, 63, GOLD, "EnvRouter ＋ 账本", "按需求发放宿主和 GPU 预算")
    panel(axis, 432, 283, 343, 63, GREEN, "容器提供者 ＋ 共用执行层", "在本机启动 GPU 命令并收结果")
    axis.plot((452, 452, 194), (246, 269, 269), color=LINE, lw=1.2)
    arrow(axis, (194, 269), (194, 283))
    label(axis, 281, 258, "申请会话租约", size=10.5)
    arrow(axis, (603, 246), (603, 283))
    arrow(axis, (432, 314), (367, 314))
    label(axis, 401, 298, "命令准入", size=10.5, center=True)
    panel(axis, 25, 373, 342, 63, GOLD, "同节点 EnvNodeService", "发放设备访问并确认物理归还")
    panel(axis, 432, 373, 343, 63, GRAY, "A 的容器与工作目录", "适配产物供下一条评分命令读取")
    arrow(axis, (194, 346), (194, 373))
    arrow(axis, (603, 346), (603, 373))
    arrow(axis, (367, 406), (432, 406))
    label(axis, 401, 390, "设备访问", size=10.5, center=True)
    label(axis, 25, 460, "箭头表示主要调用方向。A 完成后，轨迹与评分回到 PSRL 的训练批次。", size=11)
    save(figure, "flow")


def lifetimes():
    """Separate persistent host resources from two command reservations."""
    figure, axis = canvas(
        431, "会话留在节点 N，A 的下一条命令可以换卡", "教学假设。会话已创建，以 A 的第一条 GPU 命令获准作为第 0 秒。"
    )
    left = 182
    per_second = 11.35
    end = left + 50 * per_second
    for time in range(0, 51, 10):
        x = left + time * per_second
        axis.plot((x, x), (103, 292), color="#dfe7ee", linewidth=1)
        label(axis, x, 310, str(time), size=11, center=True)
    label(axis, 768, 310, "秒", size=11)
    for y, name in ((119, "A 的宿主会话"), (170, "A 的模型交互"), (221, "GPU 0"), (272, "GPU 1")):
        label(axis, 25, y, name, size=12)
    bar(axis, left, 101, end - left, 36, VIOLET, "同一个容器、工作目录、CPU 与主存租约")
    bar(axis, left + 20 * per_second, 152, 10 * per_second, 36, BLUE, "等模型")
    bar(axis, left, 203, 20 * per_second, 36, GREEN, "A 适配")
    bar(axis, left + 20 * per_second, 203, 2 * per_second, 36, GRAY)
    bar(axis, left + 22 * per_second, 203, 20 * per_second, 36, GOLD, "B 用卡")
    bar(axis, left, 254, 28 * per_second, 36, GOLD, "另一条命令先使用 GPU 1")
    bar(axis, left + 30 * per_second, 254, 18 * per_second, 36, GREEN, "A 评分")
    bar(axis, left + 48 * per_second, 254, 2 * per_second, 36, GRAY)
    label(axis, 25, 349, "第 22 秒 GPU 0 完成归还，B 获准。浅灰表示设备正在归还。", size=11)
    label(axis, 25, 376, "第 30 秒 A 用 GPU 1 评分，读取同一目录里先前写出的适配产物。", size=11)
    label(axis, 25, 403, "此图截取 GPU 命令阶段。宿主租约持续到整条轨迹清理完成。", size=11)
    save(figure, "lifetimes")


def accounting():
    """Explain the device sample and the outstanding portion of each reservation."""
    figure, axis = canvas(
        354,
        "为什么测到 42 GiB，账本却记 60 GiB？",
        "教学假设。有效预算 96 GiB，三条作业各预约 20 GiB 且各用了 14 GiB。",
    )
    left = 143
    scale = 5.42
    budget = left + 96 * scale
    axis.plot((budget, budget), (106, 258), linestyle="--", color=LINE, linewidth=1.3)
    label(axis, budget, 93, "96 GiB 预算", size=11, center=True)
    for y, name in ((150, "有进程归属"), (215, "归属未知")):
        label(axis, 25, y + 1, name, size=12)
        bar(axis, left, y - 19, 42 * scale, 38, BLUE, "卡上已用 42")
    bar(axis, left + 42 * scale, 131, 18 * scale, 38, GREEN, "待用 18")
    bar(axis, left + 60 * scale, 131, 20 * scale, 38, GOLD, "新申请 20")
    bar(axis, left + 42 * scale, 196, 60 * scale, 38, RED, "暂记三份完整预约 60")
    label(axis, left + 80 * scale + 9, 150, "80 可放", size=10.5, color=GREEN_DARK)
    label(axis, left + 102 * scale + 8, 215, "102", size=11, color=GOLD_DARK)
    label(axis, 25, 287, "已用 42 ＋ 三份未用部分 3 × (20 − 14) ＝ 60 GiB。第四条再预约 20 GiB。", size=11)
    label(axis, 25, 320, "归属未知时账面占用已超过预算，本次新申请需要等待。", size=11)
    save(figure, "accounting")


def command_return():
    """Show the output event and the later physical return acknowledgement."""
    figure, axis = canvas(
        452,
        "一条命令返回后，GPU 什么时候能给下一条？",
        "教学示意。Router 的命令状态、容器输出和节点确认沿同一方向向右。",
    )
    stages = (
        (25, GRAY, "waiting", "排队"),
        (180, GOLD, "enabling", "发设备授权"),
        (335, GREEN, "active", "容器命令运行"),
        (490, BLUE, "returning", "节点物理归还"),
        (645, GREEN, "completed", "释放 GPU 预算"),
    )
    for x, fill, name, detail in stages:
        panel(axis, x, 92, 130, 64, fill, name, detail)
    for x, _, _, _ in stages[:-1]:
        arrow(axis, (x + 130, 123), (x + 155, 123))

    label(axis, 25, 186, "执行侧", size=12)
    bar(axis, 109, 170, 220, 34, GRAY, "等准入与设备许可")
    bar(axis, 335, 170, 145, 34, GREEN, "A 运行适配")
    bar(axis, 490, 170, 285, 34, BLUE, "输出到手，A 可以处理结果")

    label(axis, 25, 238, "节点侧", size=12)
    bar(axis, 180, 221, 150, 34, GOLD, "核验容器和 epoch")
    bar(axis, 335, 221, 145, 34, GREEN, "设备已开放")
    bar(axis, 490, 221, 155, 34, BLUE, "关闭新设备访问")
    bar(axis, 645, 221, 130, 34, GREEN, "已确认归还")

    label(axis, 25, 294, "GPU 预算", size=12)
    bar(axis, 180, 277, 465, 34, GOLD, "保留本请求的预算")
    bar(axis, 645, 277, 130, 34, GREEN, "可准入 B")
    label(axis, 25, 343, "节点核对设备句柄与 CUDA 进程。异步作业可分别等待输出和物理归还。", size=11)
    panel(axis, 25, 365, 750, 61, RED, "撤销或确认出现异常", "调度器隔离相关资源，保留预算直至完成相应清理。")
    save(figure, "return")


def sharing():
    """Show what can coexist on one GPU as a vLLM replica leaves and returns."""
    figure, axis = canvas(
        537,
        "已绑定的推理卡怎样开放更多环境容量",
        "教学场景沿用节点 N。独立卡被 A、B 占用，GPU 2 有一个可退场的 vLLM 副本。",
    )
    stages = (
        (25, 87, "1 常驻共享", "独立卡满后评估 GPU 2 的余量", ((215, BLUE, "vLLM 与预留"), (109, GREEN, "旧命令"))),
        (418, 87, "2 排空、休眠", "网关暂停分发，旧环境命令继续", ((215, GRAY, "模型退场中"), (109, GREEN, "旧命令"))),
        (
            25,
            261,
            "3 核验后借出",
            "扣除确认的环境用量，核实模型释放",
            ((109, GREEN, "旧命令"), (215, GOLD, "新增环境容量")),
        ),
        (
            418,
            261,
            "4 收回并恢复",
            "关闭新环境准入，等命令物理归还",
            ((215, BLUE, "唤醒、拉取权重"), (109, VIOLET, "发布版本")),
        ),
    )
    for x, y, title, detail, parts in stages:
        panel(axis, x, y, 357, 132, GRAY, title, detail)
        start = x + 16
        for width, fill, text in parts:
            bar(axis, start, y + 66, width, 43, fill, text)
            start += width
    arrow(axis, (382, 148), (418, 148))
    axis.plot((595, 595, 203, 203), (219, 239, 239, 253), color=LINE, lw=1.2)
    arrow(axis, (203, 251), (203, 260))
    arrow(axis, (382, 325), (418, 325))
    label(axis, 25, 432, "触发借出还需低请求量持续达标，并保留足够的推理副本。", size=11)
    label(axis, 25, 463, "第 2 步沿用共享限额，第 3 步才扩大环境准入。", size=11)
    label(axis, 25, 494, "色段表示角色及可用范围。实际显存大小和等待长度取决于任务。", size=11)
    save(figure, "sharing")


def main():
    """Write screen sized PNG and editable SVG files."""
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "svg.fonttype": "none",
            "svg.hashsalt": "env-code-guide",
        }
    )
    flow()
    lifetimes()
    accounting()
    command_return()
    sharing()


if __name__ == "__main__":
    main()
