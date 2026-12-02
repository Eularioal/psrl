"""Show control confirmation and owned container deletion as separate outcomes."""

from draw_docker_mechanisms import BLUE, GREEN, GREY, ORANGE, arrow, box, canvas, label, save
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


def main():
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    fig, ax = canvas("归还确认报错：仍须尝试删除自己创建的容器")
    label(ax, 25, 65, "同一故障：会话 A 停止时，MPS 归还确认报错。以下是控制流示意。")
    for top, fixed in [(100, False), (298, True)]:
        label(ax, 25, top, "修复后：记录原错，继续删除" if fixed else "修复前：异常阻断删除", size=14)
        box(ax, 25, top + 26, 215, 107, ORANGE, "Router 控制通道", "归还确认抛出错误 E")
        box(
            ax,
            290,
            top + 26,
            235,
            107,
            GREEN if fixed else BLUE,
            "会话 A 的容器",
            "删除已尝试" if fixed else "删除未被调用",
        )
        for i in range(4):
            ax.add_patch(
                Rectangle(
                    (306 + i * 47, top + 112), 35, 10, facecolor=GREY if fixed else "#648db0", edgecolor="#8097a8"
                )
            )
        if fixed:
            arrow(ax, (240, top + 80), (290, top + 80))
        else:
            ax.plot([257, 277], [top + 70, top + 90], color="#c26332", linewidth=3)
            ax.plot([257, 277], [top + 90, top + 70], color="#c26332", linewidth=3)
        box(ax, 562, top + 26, 213, 107, ORANGE, "账本与上层结果", "仍报 E，不提前放行")
        label(
            ax,
            25,
            top + 158,
            "删除也失败：保留 E，另记删除错误，物理清理继续待确认。"
            if fixed
            else "容器可能残留。控制通道失败，不应成为跳过物理删除的理由。",
            size=12,
        )
    label(ax, 25, 500, "蓝色小块表示容器内资源；灰色表示删除已尝试，不证明资源已消失。")
    label(ax, 25, 532, "复用设备前仍需检查真实进程和容器。持续卡住与重复取消不在本次保证内。", size=11)
    save(fig, "provider-stop-failure")


if __name__ == "__main__":
    main()
