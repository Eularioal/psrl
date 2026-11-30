"""Render the NIXL walkthrough from local source and explicitly labeled teaching examples."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
INK = "#20364d"
BLUE = "#367dc0"
PALE_BLUE = "#e5f0fb"
GREEN = "#288064"
PALE_GREEN = "#e0f2e9"
ORANGE = "#c47721"
PALE_ORANGE = "#fff0d9"
PURPLE = "#805caa"
PALE_PURPLE = "#efe7f7"
GRAY = "#edf1f5"
RED = "#b7484d"


class Page:
    def __init__(self, title, subtitle):
        self.fig, self.ax = plt.subplots(figsize=(8, 5.8), dpi=100)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set(xlim=(0, 800), ylim=(580, 0))
        self.ax.axis("off")
        self.text(24, 29, title, 17, weight="bold")
        self.text(24, 61, subtitle, 12)

    def text(self, x, y, value, size=12, color=INK, **kwargs):
        self.ax.text(x, y, value, fontsize=size, color=color, va="center", linespacing=1.5, **kwargs)

    def rect(self, x, y, width, height, fill, edge="white", **kwargs):
        self.ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge, **kwargs))

    def arrow(self, start, end, color=BLUE, dashed=False, width=2):
        self.ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=15,
                color=color,
                linewidth=width,
                linestyle="--" if dashed else "-",
            )
        )

    def tiles(self, x, y, colors, labels, width=46, height=32, gap=4):
        for i, (color, label) in enumerate(zip(colors, labels, strict=True)):
            left = x + i * (width + gap)
            self.rect(left, y, width, height, color)
            self.text(left + width / 2, y + height / 2, label, 11, ha="center")

    def footer(self, value):
        self.text(24, 558, value, 10.5, color="#526679")

    def save(self, stem, pdf):
        for extension in ("png", "svg"):
            self.fig.savefig(ROOT / f"{stem}.{extension}", dpi=100)
        pdf.savefig(self.fig)
        plt.close(self.fig)


def roles(pdf):
    p = Page("1  NIXL在PSRL哪里：把权重字节送到对方内存", "核对路径：nixl_cpu。PS＝参数服务。NIXL是进程调用的传输库。")
    p.rect(24, 88, 752, 74, PALE_ORANGE)
    p.text(40, 109, "PS管理器 / 训推协调器：决定同步哪个版本、何时允许推理", 13)
    p.text(40, 140, "控制消息：目标版本、分片位置、就绪状态   ·   这些小消息不等于权重本身")
    for center in (132, 400, 668):
        p.arrow((center, 163), (center, 197), ORANGE, dashed=True)
    for x, title, subtitle, fill in [
        (24, "训练进程", "GPU显存", PALE_BLUE),
        (292, "PS存储进程", "CPU主存", PALE_GREEN),
        (560, "vLLM进程", "GPU显存", PALE_PURPLE),
    ]:
        p.rect(x, 198, 216, 176, fill)
        p.text(x + 16, 219, title, 14, weight="bold")
        p.text(x + 16, 249, subtitle)
        p.tiles(x + 16, 271, ["#bad6ef"] * 3, ["V1"] * 3, width=57)
        p.text(x + 16, 331, "本进程的NIXL agent", 12)
        p.text(x + 16, 354, "agent＝传输操作对象", 10.5)
    p.arrow((242, 286), (290, 286), width=3)
    p.arrow((510, 286), (558, 286), width=3)
    p.text(266, 261, "推送", 11, ha="center")
    p.text(534, 261, "拉取", 11, ha="center")
    p.text(24, 402, "蓝箭头搬权重：训练GPU → PS主存 → 推理GPU。在线更新无需先写磁盘。", 12)
    p.rect(24, 427, 752, 62, GRAY)
    p.text(40, 447, "首次启动才需要另一条起点：模型文件 → 读入CPU张量 → 各模型缓冲区")
    p.text(40, 475, "PS存在哪里由PSRL部署决定。nixl_cpu指PS用CPU存储，不表示全程只用CPU。", 11)
    p.text(24, 519, "EnvRouter决定环境命令用哪张卡。NIXL只执行已选定源、目的之间的搬运。", 12)
    p.footer("当前代码路径示意，省略多节点PS转发和布局转换。V1为版本标记，内存块不按容量比例。")
    p.save("01-roles", pdf)


def registration(pdf):
    p = Page("2  先登记内存，再搬数据：登记时没有复制权重", "教学场景：从PS的4 GB权重中，拉取第2个2 GB分片到vLLM。")
    for x, title, colors, labels in [
        (24, "PS：已分配CPU缓冲区", ["#bed9ed", "#a8d9c1"], ["分片0 · 2 GB", "分片1 · 2 GB"]),
        (432, "vLLM：已分配GPU缓冲区", ["#e6e0ef", "#e6e0ef"], ["原有内容", "原有内容"]),
    ]:
        p.rect(x, 92, 344, 137, PALE_BLUE if x == 24 else PALE_PURPLE)
        p.text(x + 14, 114, title, 13)
        p.tiles(x + 14, 137, colors, labels, width=155, height=43)
        p.text(x + 14, 207, "起点＋长度＋内存类型 / 设备号", 12)
    p.text(24, 255, "① 登记 register_memory", 13, weight="bold")
    p.text(24, 282, "把上述范围交给传输后端，建立访问这些字节所需的信息。")
    p.rect(24, 307, 344, 66, PALE_ORANGE)
    p.rect(432, 307, 344, 66, PALE_ORANGE)
    p.text(40, 329, "PS的连接与已登记区域信息", 12)
    p.text(40, 355, "② 交换 metadata（小份元数据）", 11)
    p.arrow((370, 341), (430, 341), ORANGE, dashed=True)
    p.text(448, 329, "vLLM知道去哪里、按什么范围读", 11)
    p.text(448, 355, "收到信息时，权重仍未搬过来", 11)
    p.rect(24, 393, 752, 96, PALE_GREEN)
    p.text(40, 415, "③ 发起READ：PS起点＋2 GB，长度2 GB → 本地目标范围", 13)
    p.tiles(40, 445, ["#a8d9c1"], ["PS分片1"], width=140)
    p.arrow((184, 461), (580, 461), width=3)
    p.text(380, 445, "此时才搬2 GB真实数据", 11, ha="center")
    p.tiles(588, 445, ["#a8d9c1"], ["vLLM目标"], width=168)
    p.text(24, 519, "READ＝本进程拉取对方数据。WRITE＝本进程推送数据给对方。", 12)
    p.footer("登记可复用，但睡眠唤醒后实际内存可能已换过。地址相同也可能必须重新登记。")
    p.save("02-registration", pdf)


def completion(pdf):
    p = Page(
        "3  发起传输 ≠ 可以推理：要跨过两道完成条件",
        "教学时间线：把vLLM权重V0更新成V1。横向只表示先后，不表示实测时长。",
    )
    positions = [160, 300, 510, 690]
    for x, label in zip(positions, ["提交", "调用已返回", "传输DONE", "模型可用"], strict=True):
        p.text(x, 105, label, 12, ha="center")
        p.ax.plot([x, x], [125, 313], color="#c3ced9", linestyle=":", linewidth=1)
    p.text(24, 158, "NIXL", 12)
    p.rect(160, 137, 350, 42, PALE_BLUE)
    p.text(335, 158, "后台传输进行中", 13, ha="center")
    p.rect(510, 137, 180, 42, PALE_GREEN)
    p.text(600, 158, "已送达目标缓冲区", 11, ha="center")
    p.text(24, 219, "目标内容", 12)
    p.tiles(160, 199, ["#bda9d8"] * 2, ["V0", "V0"], width=55)
    p.tiles(309, 199, ["#a8d9c1", "#bda9d8"], ["V1", "V0"], width=67)
    p.tiles(524, 199, ["#a8d9c1"] * 2, ["V1", "V1"], width=67)
    p.text(385, 254, "途中可能新旧混合，不能拿来推理", 12, color=RED, ha="center")
    p.text(24, 293, "vLLM", 12)
    p.rect(160, 274, 530, 39, PALE_ORANGE)
    p.text(425, 293, "暂停读取这份正在更新的权重", 12, ha="center")
    p.rect(690, 274, 86, 39, PALE_GREEN)
    p.text(733, 293, "可恢复", 12, ha="center")
    p.rect(24, 339, 752, 124, GRAY)
    p.text(40, 361, "为什么DONE之后还可能有一步？", 13, weight="bold")
    p.tiles(40, 394, [PALE_BLUE], ["连续临时缓冲区"], width=165, height=38)
    p.arrow((210, 412), (319, 412))
    p.text(266, 386, "回填", 11, ha="center")
    p.tiles(325, 394, [PALE_PURPLE], ["模型真实张量"], width=155, height=38)
    p.arrow((485, 412), (570, 412))
    p.text(650, 412, "GPU操作完成\n协调器允许新版本", 11, ha="center")
    p.text(40, 447, "本地代码对非连续分片会在READ完成后回填，并记录CUDA事件。", 11)
    p.text(24, 494, "发送端：完成前别改写或释放源数据。接收端：确认就绪后再使用。", 12)
    p.text(24, 522, "ERR / 超时：本地客户端抛错，不能把失败当成功，也不自动回滚整套权重。", 11)
    p.footer("NIXL确认这次搬运。PSRL负责张量布局、GPU同步、版本和推理恢复。图示原地更新边界。")
    p.save("03-completion", pdf)


def transports(pdf):
    p = Page(
        "4  NIXL、UCX、RDMA、NVLink分别在哪一层？",
        "上层提出搬运请求，下层按内存位置、安装的后端、硬件与配置选择可用路径。",
    )
    p.rect(24, 89, 752, 53, PALE_BLUE)
    p.text(400, 115, "应用调用NIXL：读 / 写哪些字节 → 提交任务 → 查询完成状态", 13, ha="center")
    p.arrow((400, 144), (400, 169))
    p.rect(24, 173, 752, 51, PALE_GREEN)
    p.text(400, 198, "内存传输可走UCX通信库，再使用下面的实际链路", 13, ha="center")
    rows = [
        (242, "同机 CPU ↔ GPU", "CPU主存", "PCIe等主机互连", "GPU显存", PALE_BLUE),
        (320, "同机 GPU ↔ GPU", "GPU A", "可用的P2P / NVLink等", "GPU B", PALE_PURPLE),
        (398, "跨机器", "主存或显存", "网卡 → 网络 → 网卡", "主存或显存", PALE_ORANGE),
    ]
    for y, label, source, link, dest, color in rows:
        p.text(24, y + 12, label, 11.5)
        p.rect(211, y, 125, 51, color)
        p.text(274, y + 25, source, 11, ha="center")
        p.arrow((338, y + 31), (625, y + 31))
        p.text(481, y + 10, link, 11, ha="center")
        p.rect(628, y, 148, 51, color)
        p.text(702, y + 25, dest, 11, ha="center")
    p.text(24, 477, "RDMA：网卡访问已登记内存，减少CPU参与搬运。需要相应网络与后端支持。", 11.5)
    p.text(24, 506, "NVLink：GPU互连。NIXL：调用接口。UCX：通信库。它们处于不同层。", 12)
    p.text(24, 534, "有NIXL并不保证走RDMA或NVLink，也不保证全程没有临时复制。", 12, color=RED)
    p.footer("可用路径示意，未测定本次实验的底层链路。NIXL也有存储后端，此图聚焦PSRL权重内存传输。")
    p.save("04-transports", pdf)


def payloads(pdf):
    p = Page("5  权重与KV缓存：都能搬，但解决的是两件事", "模型权重由训练改变。KV缓存是特定请求已经算过的历史内容。")
    for x, title, fill in [
        (24, "权重同步：把新策略给推理", PALE_BLUE),
        (414, "KV迁移：换实例后接着生成", PALE_PURPLE),
    ]:
        p.rect(x, 90, 362, 275, fill)
        p.text(x + 15, 114, title, 13, weight="bold")
    p.text(40, 151, "训练产出V1，vLLM还持有V0")
    p.tiles(40, 176, ["#a8d9c1"] * 3, ["V1"] * 3, width=99)
    p.arrow((201, 211), (201, 257))
    p.text(220, 237, "经PS拉取", 11)
    p.tiles(40, 263, ["#a8d9c1"] * 3, ["V1"] * 3, width=99)
    p.text(40, 322, "结果：后续推理使用新参数", 12)
    p.text(430, 151, "请求A：已经处理20,000个token")
    p.text(430, 182, "实例甲", 11)
    p.tiles(497, 168, ["#d5c3ec"] * 4, ["KV"] * 4, width=57)
    p.arrow((632, 207), (632, 257))
    p.text(447, 237, "转移已有缓存", 11)
    p.text(430, 279, "实例乙", 11)
    p.tiles(497, 263, ["#d5c3ec"] * 4, ["KV"] * 4, width=57)
    p.text(430, 322, "结果：可能省下重复计算历史token", 11)
    p.text(24, 390, "KV复用还要匹配：模型版本、相同前缀、缓存格式及并行布局。", 12)
    p.text(24, 418, "只把字节搬过去，不会自动完成请求迁移，也不保证旧版本KV仍然有效。", 12)
    p.rect(24, 443, 752, 91, PALE_GREEN)
    p.text(40, 464, "当前核对的实验：权重同步开启，LMCache缓存通道未开启", 13, weight="bold")
    p.text(40, 492, "ps_mode = nixl_cpu     lmcache.enable = False     enable_p2p = False", 11)
    p.text(40, 519, "配置里出现 p2p_transfer_channel = nixl，单凭这一项不能认定KV迁移已运行。", 11)
    p.footer("上半为用途教学，20,000为假设。下半来自2026-11-26高显存10步episode组启动配置。")
    p.save("05-payloads", pdf)


def sharing(pdf):
    p = Page(
        "6  与Env共卡：能否重叠由调度决定，NIXL负责搬", "同卡示意：vLLM更新自己的权重，环境进程使用另一份模型或张量。"
    )
    p.rect(24, 91, 752, 137, GRAY)
    p.text(40, 113, "同一张GPU的显存", 13, weight="bold")
    p.rect(40, 136, 287, 70, PALE_PURPLE)
    p.text(183, 157, "vLLM权重：V0 → V1", 13, ha="center")
    p.text(183, 188, "写入时暂停读取这份权重", 11, ha="center")
    p.rect(337, 136, 211, 70, PALE_BLUE)
    p.text(443, 157, "KV / 工作区 / 余量", 12, ha="center")
    p.text(443, 188, "要预留峰值需求", 11, ha="center")
    p.rect(558, 136, 202, 70, PALE_GREEN)
    p.text(659, 157, "环境的独立张量", 12, ha="center")
    p.text(659, 188, "不被此次权重覆盖", 11, ha="center")
    p.text(24, 253, "内存独立提供重叠的可能，但仍需准入、更新保护，并承担带宽和计算竞争。", 11.5)
    p.text(24, 291, "如果调度仍要求先等环境结束，单纯提高传输速度能省多少？", 13, weight="bold")
    p.text(24, 319, "教学假设：从同步请求发出计时，只看PS→vLLM这跳，4 GB，先等2秒。", 11)
    x0, scale = 185, 230
    for y, label, speed, duration in [(356, "20 GB/s", 20, 0.2), (422, "40 GB/s", 40, 0.1)]:
        p.text(24, y + 18, label, 12)
        p.rect(x0, y, 2 * scale, 36, PALE_ORANGE)
        p.text(x0 + scale, y + 18, "等环境：2秒", 12, ha="center")
        p.rect(x0 + 2 * scale, y, duration * scale, 36, BLUE)
        p.text(x0 + 2 * scale + duration * scale + 9, y + 18, f"{2 + duration:.1f}秒", 11)
        p.text(x0, y + 49, f"搬运：4 GB ÷ {speed} GB/s = {duration:.1f}秒", 11)
    p.text(24, 510, "带宽翻倍只省0.1秒。消除那2秒等待，需要另做安全重叠或调度优化。", 12)
    p.text(24, 535, "即使允许重叠，实际搬运也可能因竞争变慢，必须测总完成时间。", 11.5)
    p.footer("教学算例，省略固定开销与布局转换。资源图不按比例，不表示当前所有实验开启并行更新。")
    p.save("06-sharing", pdf)


def main():
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    with PdfPages(ROOT / "NIXL图解.pdf") as pdf:
        for draw in (roles, registration, completion, transports, payloads, sharing):
            draw(pdf)
        metadata = pdf.infodict()
        metadata["Title"] = "NIXL图解：PSRL中的内存搬运与完成边界"
        metadata["Subject"] = "源码核对与教学示意，不是新的GPU性能实验"


if __name__ == "__main__":
    main()
