"""Render five startup stages, their shared map and the startup optimization recall."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "experiments"
BLUE, PURPLE, GREEN = "#d8e7f5", "#e5def3", "#d9ece2"
GRAY, ORANGE, INK = "#edf0f4", "#f7dfb9", "#243b53"


class Canvas:
    pdf = None

    def __init__(self, title, subtitle):
        self.fig, self.ax = plt.subplots(figsize=(8, 5.6), dpi=100)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set(xlim=(0, 800), ylim=(560, 0))
        self.ax.axis("off")
        self.text(25, 32, title, size=17)
        self.text(25, 64, subtitle, size=12)

    def text(self, x, y, label, size=12, color=INK, **kwargs):
        self.ax.text(x, y, label, fontsize=size, color=color, va="center", **kwargs)

    def box(self, x, y, w, h, color=GRAY):
        self.ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", facecolor=color, edgecolor="white")
        )

    def arrow(self, start, end, label=None, dotted=False):
        self.ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=16,
                color="#657b91",
                linewidth=1.8,
                linestyle=":" if dotted else "-",
            )
        )
        if label:
            self.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 - 14, label, size=11, ha="center")

    def weights(self, x, y, count=5):
        for i in range(count):
            self.ax.add_patch(Rectangle((x + i * 23, y), 18, 23, facecolor="#648eb9", edgecolor="white"))

    def program(self, x, y, w, title, detail, color=BLUE):
        self.box(x, y, w, 92, color)
        self.ax.plot([x + 10, x + w - 10], [y + 30, y + 30], color="white", linewidth=2)
        self.text(x + 12, y + 17, title, size=13)
        self.text(x + 12, y + 53, detail, size=12)

    def gpu(self, x, y, label, detail, color, w=82):
        self.box(x, y, w, 75, color)
        self.text(x + w / 2, y + 22, label, size=12, ha="center")
        self.text(x + w / 2, y + 51, detail, size=11, ha="center")

    def finish(self, name, result):
        self.box(25, 493, 750, 45, GREEN)
        self.text(40, 515, result, size=12)
        for suffix in ("png", "svg"):
            self.fig.savefig(OUT / f"startup-{name}.{suffix}", dpi=100)
        if self.pdf is not None:
            self.pdf.savefig(self.fig)
        plt.close(self.fig)


def stage_one():
    c = Canvas("① 检查机器，再启动训练主程序", "同一场景：8张GPU，任务A还没有开始。检查通过后才往下走。")
    c.text(30, 103, "预定资源：2张训练卡＋3张推理卡＋3张环境卡", size=14)
    for i, kind in enumerate(["训练"] * 2 + ["推理"] * 3 + ["环境"] * 3):
        c.gpu(27 + i * 94, 126, kind, "查占用", {"训练": BLUE, "推理": PURPLE, "环境": GREEN}[kind])
    c.box(25, 225, 750, 69, GRAY)
    c.text(40, 247, "还要检查：Docker能响应　｜　代码和依赖路径正确　｜　配置能解析", size=13)
    c.text(40, 274, "Docker负责运行环境工具。此时先探活，还没有执行任务A的工具。")
    c.arrow((400, 295), (400, 332), "检查通过")
    c.program(25, 351, 333, "Ray：帮助多个程序协作", "准备启动进程、在进程间传消息")
    c.program(441, 351, 334, "训练主程序：driver", "读取配置，发起这次PSRL作业")
    c.arrow((359, 395), (439, 395), "连接")
    c.finish("stage-1", "本段终点：训练主程序已启动。还没有完成模型准备或策略训练。")


def stage_two():
    c = Canvas(
        "② 建立管理服务：先把各项工作分给负责的程序",
        "进程＝一个正在运行的程序。下面是职责示意，不表示它们完全串行启动。",
    )
    c.program(235, 94, 330, "训练主程序与总控逻辑", "读取本次分卡和任务配置")
    for x, y, title, detail, color in (
        (25, 225, "参数服务管理", "安排权重的保管与分发", BLUE),
        (415, 225, "模型请求入口：SMG网关", "以后把问题转给vLLM", PURPLE),
        (25, 356, "数据准备", "准备题目、分词和训练配置", BLUE),
        (415, 356, "EnvRouter：环境资源管理员", "建账本：哪些卡可用、容量多少", GREEN),
    ):
        c.program(x, y, 360, title, detail, color)
    c.arrow((300, 187), (205, 224))
    c.arrow((500, 187), (595, 224))
    c.text(30, 337, "同一总控还准备下面两项：", size=12)
    c.text(30, 469, "历史视觉两步：此段199.02秒含多项准备；Router自身创建仅1.64秒。", size=12)
    c.finish("stage-2", "本段终点：EnvRouter已建立。它管理环境资源，模型权重还需继续准备。")


def stage_three():
    c = Canvas(
        "③ 从模型文件读出参数，先在参数服务中备好", "参数服务简称PS：运行中保管和分发策略权重。这里还没有训练更新。"
    )
    c.box(25, 108, 190, 155, GRAY)
    c.text(40, 135, "磁盘检查点文件", size=14)
    c.weights(43, 160)
    c.text(40, 218, "保存初始策略权重")
    c.arrow((216, 185), (295, 185), "读入")
    c.box(295, 108, 480, 155, BLUE)
    c.text(313, 135, "参数服务的内存：存放初始权重", size=14)
    c.box(310, 151, 209, 94, "#f7fafd")
    c.box(538, 151, 219, 94, "#f7fafd")
    c.text(323, 173, "供训练取用的布局")
    c.text(551, 173, "供推理取用的布局")
    c.weights(323, 192)
    c.weights(551, 192)
    c.text(30, 301, "“广播”：按需要分发给其他PS工作进程，并准备不同布局。", size=13)
    c.box(25, 333, 750, 115, GRAY)
    c.text(40, 358, "同期还在准备模型进程、内存空间和权重传输通道。", size=13)
    c.text(40, 390, "训练／推理进程已经创建，也不等于已经拿到本次初始策略权重。")
    c.text(40, 422, "历史视觉两步：此段245.97秒，不能全部算成广播或读磁盘。")
    c.finish("stage-3", "本段终点：参数服务报告初始广播完成。实际模型进程随后还要取走权重。")


def stage_four():
    c = Canvas("④ 模型取到权重，再接通环境控制接口", "先把模型准备到可服务，再完成安全检查。表中这一段包含多种动作。")
    c.box(25, 113, 215, 133, BLUE)
    c.text(40, 139, "参数服务已备好权重", size=13)
    c.weights(45, 165)
    c.text(40, 222, "内存中的策略参数")
    c.arrow((241, 174), (352, 174), "初始拉取")
    for i, kind in enumerate(["训", "训", "推", "推", "推"]):
        c.gpu(359 + i * 84, 126, f"{kind}GPU", "装入权重", BLUE if kind == "训" else PURPLE, w=78)
    c.text(361, 228, "模型进程取权重，并登记可服务的版本。", size=12)
    c.box(25, 281, 750, 172, GRAY)
    c.text(40, 307, "再接通Env控制：Router需要能调用对应vLLM的控制接口。", size=13)
    c.program(40, 334, 210, "EnvRouter", "持有服务调用引用", GREEN)
    c.arrow((251, 378), (362, 378), "检查余量")
    c.program(363, 334, 210, "对应vLLM服务", "返回共享是否安全", PURPLE)
    c.arrow((574, 378), (626, 378))
    c.box(627, 334, 128, 92, GREEN)
    c.text(691, 358, "校验通过", ha="center", size=13)
    c.text(691, 391, "开放准入", ha="center", size=12)
    c.finish("stage-4", "本段终点：开始创建采样管理器。历史视觉组此段35.29秒，含多项工作。")


def stage_five():
    c = Canvas(
        "⑤ 把任务交给Agent：初始化计时到此结束", "采样＝收集Agent完成任务的经历。轨迹（episode）＝一个任务的完整经历。"
    )
    for i, label in enumerate(["任务C", "任务B", "任务A"]):
        c.box(25 + i * 18, 106 + i * 12, 105, 77, GRAY)
        c.text(40 + i * 18, 129 + i * 12, label, size=13)
    c.arrow((170, 158), (237, 158), "派发")
    c.program(240, 113, 235, "采样管理器", "组织任务分派与结果收集", BLUE)
    c.arrow((476, 158), (540, 158))
    c.program(543, 113, 232, "Agent开始任务A", "先写轨迹开始记录", GREEN)
    c.ax.plot([25, 775], [250, 250], color="#25896a", linestyle="--", linewidth=2)
    c.text(30, 234, "监控发现首条记录文件：本实验停止计算初始化时间", color="#24795e", size=13)
    c.text(30, 284, "下面这些交互随后才发生，不要求在初始化阶段全部完成：", size=12)
    labels = [
        ("请求模型", "选择参数", PURPLE),
        ("执行工具", "环境GPU计算", GREEN),
        ("继续交互", "得到最终评分", GREEN),
        ("完整轨迹", "交给训练侧", BLUE),
    ]
    for i, (title, detail, color) in enumerate(labels):
        x = 25 + i * 195
        c.program(x, 320, 165, title, detail, color)
        if i < 3:
            c.arrow((x + 166, 366), (x + 193, 366), dotted=True)
    c.text(30, 456, "任务A完成后，还要满足组批条件，PSRL才进行策略训练。", size=13)
    c.finish("stage-5", "本段终点：至少一条任务已经开工，不表示轨迹完成，也不表示训练step完成。")


def whole_map():
    c = Canvas(
        "把五段串起来：每到一个路标，系统准备好了什么？",
        "状态示意，不按耗时比例绘制。服务内部的准备可以并行。沿用同一任务A。",
    )
    xs = [162, 285, 408, 531, 654]
    for i, (x, title) in enumerate(zip(xs, ["① 检查启动", "② 建立管理", "③ 备好权重", "④ 模型接通", "⑤ 任务开工"])):
        c.box(x, 97, 119, 43, BLUE)
        c.text(x + 59, 118, title, size=12, ha="center")
        if i < 4:
            c.arrow((x + 119, 119), (x + 124, 119))
    rows = [
        ("管理程序", ["主程序启动", "Router建立", "继续协作", "接口已接通", "派发任务A"]),
        ("初始策略权重", ["磁盘文件", "准备读取", "PS内存就绪", "模型已取到", "用于回答"]),
        ("完整组共享卡", ["尚未建立", "保持阻塞", "保持阻塞", "校验后开放", "按需申请"]),
        ("任务A", ["尚未派发", "尚未派发", "尚未派发", "尚未派发", "写开始记录"]),
    ]
    for row, (label, values) in enumerate(rows):
        y = 158 + row * 65
        c.text(28, y + 26, label, size=13)
        for col, (x, value) in enumerate(zip(xs, values)):
            color = GRAY if (row == 3 and col < 4) or (row == 2 and col < 3) else [BLUE, PURPLE, GREEN, GREEN][row]
            c.box(x, y, 119, 53, color)
            if row == 0:
                c.ax.plot([x + 8, x + 111], [y + 17, y + 17], color="white", linewidth=2)
                c.text(x + 59, y + 34, value, size=11, ha="center")
            elif row == 1:
                c.text(x + 59, y + 14, value, size=11, ha="center")
                for index in range(4):
                    c.ax.add_patch(
                        Rectangle(
                            (x + 18 + index * 22, y + 29),
                            16,
                            16,
                            facecolor="#648eb9" if col >= 2 else "#acbac7",
                            edgecolor="white",
                        )
                    )
            elif row == 2:
                c.text(x + 59, y + 14, value, size=11, ha="center")
                c.ax.plot([x + 35, x + 35, x + 84, x + 84], [y + 49, y + 30, y + 30, y + 49], color="#8296a7")
                if col < 3:
                    c.ax.plot([x + 38, x + 81], [y + 39, y + 39], color="#ad7865", linewidth=3)
                else:
                    c.arrow((x + 59, y + 48), (x + 59, y + 30))
            else:
                c.text(x + 59, y + 26, value, size=11, ha="center")
    c.text(28, 439, "表格里的计时方法：两个相邻路标的时间差＝这一段的耗时。", size=13)
    c.text(28, 470, "静态组和完整方案都要完成这条启动链；完整方案还要连接共享控制。", size=12)
    c.finish("whole-map", "五段结束才有任务开工。第一条完整轨迹和第一次策略更新，还在后面。")


def optimization():
    c = Canvas(
        "回顾修改：让独立准备并行，去掉用不上的加载",
        "仅比较权重和控制准备。40／30／2秒是教学假设，不是整个初始化耗时。",
    )
    c.text(25, 103, "修改前：权重准备完，再建立控制连接", size=14)
    scale = 7.3
    for start, length, color, label in [
        (0, 40, BLUE, "③ 准备权重40秒"),
        (40, 30, ORANGE, "④ 连接准备30秒"),
        (70, 2, GREEN, ""),
    ]:
        c.box(100 + start * scale, 126, length * scale, 43, color)
        if label:
            c.text(100 + (start + length / 2) * scale, 147, label, ha="center")
    c.text(640, 147, "72秒卡可用", size=12)
    c.text(25, 206, "修改后：两个进程同时准备，最后仍要检查", size=14)
    c.text(25, 248, "模型", size=12)
    c.text(25, 302, "Router", size=12)
    c.box(100, 226, 40 * scale, 43, BLUE)
    c.text(100 + 20 * scale, 247, "③ 准备权重40秒", ha="center")
    c.box(100, 280, 30 * scale, 43, ORANGE)
    c.text(100 + 15 * scale, 301, "③ 提前连接30秒", ha="center")
    c.box(100 + 40 * scale, 280, 2 * scale, 43, GREEN)
    c.arrow((100 + 40 * scale, 269), (100 + 41 * scale, 279))
    c.text(435, 299, "④ 检查2秒 → 42秒卡可用", size=12)
    c.text(100, 348, "提前连接期间，共享卡仍阻塞。没有提前塞环境命令。", size=12)
    c.box(25, 378, 750, 93, GRAY)
    c.text(40, 401, "另一处修改：当前用Qwen，去掉无条件加载GPT-OSS词表。", size=13)
    c.text(40, 435, "确实需要该词表的解析路径仍按需加载，避免无关下载拖住启动。", size=12)
    c.finish("optimization-recall", "验证边界：CPU真实Ray小实验66.26→41.61秒；完整PSRL提速还没有重测。")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    with PdfPages(OUT / "psrl-startup-visual-guide.pdf") as pdf:
        Canvas.pdf = pdf
        for draw in (stage_one, stage_two, stage_three, stage_four, stage_five, whole_map, optimization):
            draw()
