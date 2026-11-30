"""Draw Docker objects, container lookup paths and command state lifetimes."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "experiments"
INK = "#193348"
BLUE = "#e6f1fa"
GREEN = "#e2f3e9"
ORANGE = "#fff0df"
GREY = "#edf0f3"


def canvas(title):
    fig = plt.figure(figsize=(8, 5.6), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 800), ylim=(560, 0))
    ax.axis("off")
    label(ax, 24, 30, title, size=17)
    return fig, ax


def label(ax, x, y, text, size=12, color=INK):
    ax.text(x, y, text, ha="left", va="center", fontsize=size, color=color, linespacing=1.5)


def box(ax, x, y, width, height, color, title, body="", dashed=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=8",
            facecolor=color,
            edgecolor="#8097a8",
            linestyle="--" if dashed else "-",
        )
    )
    label(ax, x + 12, y + 22, title, size=13)
    if body:
        label(ax, x + 12, y + height / 2 + 15, body)


def arrow(ax, start, end, color="#486981"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, color=color, linewidth=1.7))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=100)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


def objects():
    fig, ax = canvas("① 一次 rollout 的 Docker 环境由哪些对象组成？")
    label(ax, 24, 62, "教学场景：会话 A，项目 episode-a；图中资源都位于同一台 Linux 主机。", size=11)
    box(ax, 25, 88, 220, 90, ORANGE, "Compose：读取配置", "main、镜像、目录挂载")
    box(ax, 310, 88, 465, 90, BLUE, "dockerd：常驻的 Docker 后台服务", "经 API 接收创建、查询、执行、删除请求")
    arrow(ax, (245, 132), (310, 132))
    label(ax, 325, 199, "本机 API 入口：/var/run/docker.sock", size=11)
    box(ax, 25, 223, 220, 130, GREY, "镜像：只读模板", "Python／系统库\n用于创建 C1、C2……")
    box(ax, 310, 223, 465, 243, "#f6f9fb", "容器 C1：A 的 main 服务", "")
    arrow(ax, (245, 278), (310, 278))
    arrow(ax, (545, 178), (545, 223))
    box(ax, 325, 268, 208, 82, BLUE, "进程与主存", "sleep、python task.py")
    box(ax, 550, 268, 208, 82, GREEN, "自己的可写层", "文件保留到容器删除")
    box(ax, 325, 365, 433, 78, ORANGE, "挂载目录 /artifact", "映射主机目录，产物可以跨容器保留")
    box(ax, 25, 379, 220, 87, GREEN, "主机目录", "./artifact/adapter.bin")
    arrow(ax, (245, 417), (325, 417))
    label(ax, 25, 501, "镜像提供文件模板；容器内的进程真正执行代码。", size=13)
    label(ax, 25, 531, "GPU 是否准入和何时归还，由 Env 调度与执行协议另外控制。", size=12)
    save(fig, "docker-objects-explained")


def lookup():
    fig, ax = canvas("② 查同一个 C1：从 Compose 查询改为直接 API")
    label(ax, 24, 63, "起点相同：容器 C1 已创建。现在只想知道会话 A 的 main 容器 ID。", size=11)
    box(ax, 25, 98, 190, 85, ORANGE, "旧：PSRL / Harbor", "启动查询子进程")
    box(ax, 268, 98, 230, 115, ORANGE, "Docker CLI + Compose", "加载插件、读取配置\n发出容器查询")
    arrow(ax, (215, 140), (268, 140))
    box(ax, 538, 98, 236, 314, BLUE, "同一个 dockerd", "")
    label(ax, 552, 155, "当前容器管理表", size=13)
    for y, text in [
        (197, "ID：C1"),
        (232, "project：episode-a"),
        (267, "service：main"),
        (302, "lease：L-A"),
        (337, "state：running"),
    ]:
        label(ax, 552, y, text, size=12)
    label(ax, 552, 385, "按筛选条件返回结果", size=11)
    arrow(ax, (498, 150), (538, 150))
    label(ax, 25, 242, "旧 10 秒超时：等子进程输出与退出；内部慢因未知。", size=11)
    box(ax, 25, 290, 190, 95, GREEN, "新：PSRL Python", "直接请求本机 API")
    box(ax, 268, 290, 230, 122, GREEN, "本次修复的查询", "项目＋服务＋租约筛选\n唯一性、运行状态核验")
    arrow(ax, (215, 339), (268, 339))
    arrow(ax, (498, 359), (538, 359))
    label(ax, 25, 452, "两条路径都向 Docker 询问已有状态，没有绕开后台服务。", size=13)
    label(ax, 25, 487, "取得 ID 后：Env 核验并准入 GPU → 执行命令 → 确认物理归还。", size=12)
    label(ax, 25, 527, "新路径最多两次只读尝试；后台持续阻塞仍会失败，不重跑 GPU 命令。", size=11)
    save(fig, "docker-lookup-paths-explained")


def lifetime():
    fig, ax = canvas("③ 容器保留，不等于模型主存和显存一直保留")
    label(ax, 24, 63, "教学前提：direct command；每条 Python 命令独立运行、结束即退出。", size=11)
    for x, title, process, gpu, file in [
        (25, "命令 1：适配执行中", "Python P1：模型在主存", "GPU 预算已获准", "写入 adapter.bin"),
        (282, "两条命令之间", "P1 已退出：主存释放", "物理清理后归还预算", "adapter.bin 仍在"),
        (539, "命令 2：验证执行中", "Python P2：重新加载", "再次申请 GPU 预算", "读取 adapter.bin"),
    ]:
        box(ax, x, 100, 236, 294, "#f6f9fb", title)
        label(ax, x + 12, 158, "同一个容器 C1", size=13)
        box(ax, x + 10, 184, 216, 58, BLUE if x != 282 else GREY, process)
        box(ax, x + 10, 258, 216, 58, GREEN if x != 282 else GREY, gpu)
        label(ax, x + 12, 359, file, size=12)
    arrow(ax, (261, 150), (282, 150))
    arrow(ax, (518, 150), (539, 150))
    box(ax, 25, 424, 750, 96, ORANGE, "如果随后删除 C1，再从同一镜像创建 C2", "")
    label(ax, 38, 474, "ID 会变化；C1 可写层删除；挂载到主机的产物可保留；进程内存需重建。", size=12)
    label(ax, 25, 542, "显式常驻进程可保留内存状态，必须另外管理版本、预算与清理。", size=11)
    save(fig, "docker-state-lifetimes-explained")


def web_roles():
    fig, ax = canvas("④ 网站后端、Docker daemon：谁处理哪种请求？")
    label(ax, 24, 64, "教学场景：笔记网站 notebook，部署在同一台 Linux 主机。", size=11)
    box(ax, 25, 90, 750, 155, "#f6f9fb", "管理容器：部署时创建环境，运行时查询与维护")
    box(ax, 40, 137, 225, 85, ORANGE, "开发者的 Docker 客户端", "compose up / ps / logs")
    box(ax, 355, 137, 400, 85, BLUE, "dockerd：Docker daemon", "常驻接收 API，管理容器、网络和卷")
    arrow(ax, (265, 177), (355, 177))
    label(ax, 280, 154, "管理请求", size=10)
    arrow(ax, (556, 245), (556, 277))
    label(ax, 573, 261, "创建／管理", size=10)
    box(ax, 25, 277, 750, 205, "#f6f9fb", "处理业务：用户点击“保存笔记”之后")
    box(ax, 40, 332, 190, 122, ORANGE, "浏览器：前端", "显示编辑页面\n发送保存请求")
    box(ax, 295, 332, 215, 122, GREEN, "api 容器：网站后端", "Python 业务进程\n检查用户，保存笔记")
    box(ax, 570, 332, 185, 122, BLUE, "db 容器：数据库", "PostgreSQL 进程\n写入笔记记录")
    arrow(ax, (230, 390), (295, 390))
    arrow(ax, (510, 390), (570, 390))
    label(ax, 243, 367, "HTTP", size=11)
    label(ax, 523, 367, "SQL", size=11)
    label(ax, 25, 514, "业务请求沿下排执行，dockerd 管理这些容器，不解释笔记业务。", size=12)
    label(ax, 25, 544, "“后端”描述职责，“daemon”描述后台服务进程的运行方式。", size=12)
    save(fig, "docker-web-roles")


def web_network():
    fig, ax = canvas("⑤ 端口与 localhost：请求怎样到达正确的进程？")
    label(ax, 24, 63, "教学场景：浏览器也在这台主机上，Compose 使用默认 bridge 网络。", size=11)
    box(ax, 25, 88, 750, 95, ORANGE, "宿主机上的浏览器", "访问 http://127.0.0.1:8080 → 主机发布端口 8080")
    arrow(ax, (212, 183), (212, 259))
    label(ax, 235, 211, 'ports: ["127.0.0.1:8080:8000"]', size=12)
    label(ax, 235, 239, "主机地址：主机端口：容器端口", size=11)
    box(ax, 25, 259, 750, 216, "#f6f9fb", "Compose 网络 notebook_default")
    box(
        ax,
        42,
        309,
        300,
        140,
        GREEN,
        "api 容器",
        "应用监听 0.0.0.0:8000\n连接数据库：db:5432\nlocalhost 指 api 容器自身",
    )
    box(ax, 448, 309, 309, 140, BLUE, "db 容器", "数据库监听 5432\n服务名 db 解析到当前容器\nlocalhost 指 db 容器自身")
    arrow(ax, (342, 364), (448, 364))
    label(ax, 359, 341, "db:5432", size=11)
    label(ax, 25, 507, "api → db 走内部网络，无需把数据库端口发布到宿主机。", size=12)
    label(ax, 25, 539, "从 api 连接 localhost:5432 会找自己，通常无法找到 db。", size=12)
    save(fig, "docker-web-network")


def build_volume():
    fig, ax = canvas("⑥ 更新程序与保留数据：镜像、容器和卷各管什么？")
    label(ax, 24, 63, "教学场景：笔记网站升级 api，数据库只做兼容的同版本重建。", size=11)
    box(ax, 25, 88, 750, 169, "#f6f9fb", "① 发布程序：Dockerfile 说明怎样制作镜像")
    box(ax, 42, 137, 205, 96, ORANGE, "代码＋依赖清单", "Dockerfile：构建步骤")
    box(ax, 295, 137, 199, 96, BLUE, "api 镜像 v2", "构建出的文件模板")
    box(ax, 548, 137, 207, 96, GREEN, "新 api 容器", "启动 v2 的业务进程")
    arrow(ax, (247, 185), (295, 185))
    arrow(ax, (494, 185), (548, 185))
    box(ax, 25, 280, 750, 204, "#f6f9fb", "② 保留数据：db 的数据目录挂载同一个命名卷")
    box(ax, 42, 330, 205, 125, GREY, "旧 db 容器 D1", "删除 D1\n其自身可写层删除")
    box(ax, 295, 330, 199, 125, ORANGE, "命名卷 dbdata", "宿主机上的持久文件\n笔记记录仍然保留")
    box(ax, 548, 330, 207, 125, GREEN, "新 db 容器 D2", "挂载相同卷\n读取已有数据库")
    arrow(ax, (247, 390), (295, 390))
    arrow(ax, (494, 390), (548, 390))
    label(ax, 25, 515, "Dockerfile 定义怎么构建，Compose 定义怎么组合运行。", size=12)
    label(ax, 25, 544, "卷跨容器保留，不自动跨机器复制，也不代替数据库备份。", size=12)
    save(fig, "docker-build-volume")


def readiness():
    fig, ax = canvas("⑦ 容器在运行，服务就一定准备好了吗？")
    label(ax, 24, 63, "教学时间线：数据库初始化需要 8 秒，两种策略使用同一初始条件。", size=11)
    left, right = 190, 750
    scale = (right - left) / 12
    for second in (0, 1, 4, 8, 12):
        x = left + second * scale
        ax.plot([x, x], [111, 409], color="#dbe3e9", lw=1)
        label(ax, x - 7, 93, str(second), size=11)
    label(ax, 25, 94, "启动后时间 / 秒", size=12)
    rows = [(140, "db（两组相同）"), (245, "只看 running"), (350, "等待 healthy")]
    for y, name in rows:
        label(ax, 25, y + 25, name, size=12)
    box(ax, left, 140, scale * 8, 58, ORANGE, "初始化中，还不能接收查询")
    box(ax, left + scale * 8, 140, scale * 4, 58, GREEN, "可以接收查询")
    ax.plot(left + scale, 273, "o", color="#c45148", markersize=8)
    label(ax, left + scale + 18, 273, "第 1 秒：api 启动后连接失败", size=12)
    box(ax, left, 350, scale * 8, 58, GREY, "Compose 等待数据库健康检查通过")
    box(ax, left + scale * 8, 350, scale * 4, 58, GREEN, "api 开始连接")
    label(ax, 25, 449, "healthcheck：主动检查可用性，例如数据库能否接受连接。", size=12)
    label(ax, 25, 482, "depends_on + service_healthy：部署时等依赖健康后再启动 api。", size=12)
    label(ax, 25, 515, "运行中数据库仍可能重启，api 还需要有界重连和错误处理。", size=12)
    label(ax, 25, 545, "unhealthy 本身不会让普通 Docker 重启策略自动重启容器。", size=11)
    save(fig, "docker-readiness-timeline")


def network_admission():
    fig, ax = canvas("⑧ 显存空闲，为什么会话仍无法执行 GPU 命令？")
    label(ax, 24, 63, "本次部署结构：每个会话有独立 Compose 项目与网络；下图以 A、B 为例。", size=11)
    box(
        ax,
        25,
        89,
        750,
        76,
        ORANGE,
        "Docker 子网池：先给每个项目划出一段地址",
        "A 分到一个子网；B 要另一段，不能与 A 或已有路由重叠。",
    )
    for x, who, subnet in ((25, "A", "子网 A"), (415, "B", "子网 B")):
        arrow(ax, (x + 180, 165), (x + 180, 199))
        box(ax, x, 199, 360, 216, "#f6f9fb", f"会话 {who}：独立项目 / {subnet}")
        box(ax, x + 14, 242, 332, 65, BLUE, "main：运行任务的 Python 进程", "准备好容器后，才可能执行评分命令")
        box(
            ax,
            x + 14,
            320,
            332,
            75,
            GREEN,
            "网络 sidecar：执行访问规则",
            "main 与它共享网络命名空间\nno-network 限制访问，仍需创建网络",
        )
    box(
        ax,
        25,
        435,
        360,
        95,
        "#fde5e1",
        "失败发生在最上面的地址分配",
        "新网络建不出 → 容器未就绪\n→ 环境 GPU 命令无法开始",
    )
    box(
        ax,
        415,
        435,
        360,
        95,
        GREY,
        "GPU 是另一本资源账",
        "显存有余量，不会增加可分配子网\n逐命令还 GPU，也不会删除会话网络",
    )
    save(fig, "docker-network-admission")


def subnet_capacity():
    fig, ax = canvas("⑨ 修复的是子网数量：每个色块代表一个网络")
    label(ax, 24, 64, "上：故障现场的地址配置。下：本批修复后的容量与验证结果。", size=11)
    label(ax, 25, 103, "原配置：31 个项目网络占用默认池，继续创建时报错", size=13)
    for i in range(31):
        x, y = 28 + (i % 16) * 46, 129 + (i // 16) * 37
        box(ax, x, y, 40, 27, BLUE, "")
    box(ax, 28 + 15 * 46, 166, 40, 27, "#fde5e1", "")
    label(ax, 25, 222, "现场：15 个 /16 ＋ 16 个 /20。一个网络占整段地址，不是只占一个 IP。", size=11)
    label(ax, 25, 254, "因此一个子网内还有大量空地址，也不能自动再开一个独立网络。", size=12)
    label(ax, 25, 301, "新配置：/17 地址范围切成 /24，提供 128 个候选子网", size=13)
    for i in range(128):
        x, y = 28 + (i % 32) * 23, 325 + (i // 32) * 27
        box(ax, x, y, 19, 21, GREEN if i < 40 else GREY, "")
    label(ax, 25, 454, "绿色：实测同时创建 40 个网络通过；灰色：其余 88 个容量位置示意。", size=11)
    label(ax, 25, 488, "32768 个地址 ÷ 每网 256 个地址 = 128 个网络（仍须避开已有路由）。", size=11)
    label(ax, 25, 527, "128 不是 GPU 并发数：CPU、主存、显存、计算竞争仍分别约束任务。", size=12)
    save(fig, "docker-subnet-capacity")


if __name__ == "__main__":
    font = Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    if "--network-failure" not in sys.argv:
        objects()
        lookup()
        lifetime()
        web_roles()
        web_network()
        build_volume()
        readiness()
    network_admission()
    subnet_capacity()
