"""Draw resource close attempts after a primary training failure."""

from draw_docker_mechanisms import BLUE, GREEN, ORANGE, arrow, canvas, label, save
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


def main():
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    fig, ax = canvas("异常收尾：一个清理失败，还能关闭后面的资源吗？")
    label(ax, 25, 64, "同一情景：训练报错 A → Env 清理又报错 B。横轴表示先后，无时间比例。")
    for top, fixed in [(102, False), (294, True)]:
        label(
            ax, 25, top - 14, "新：逐项尝试，最终仍报 A" if fixed else "旧：第一次清理异常中断后续，最终报 B", size=13
        )
        arrow(ax, (190, top + 25), (760, top + 25))
        label(ax, 198, top + 9, "训练失败 A", size=11)
        label(ax, 355, top + 9, "Env 清理报 B", size=11)
        label(ax, 590, top + 9, "后续收尾", size=11)
        for index, name in enumerate(["Env 服务", "回放缓冲区", "数据传输队列"]):
            y = top + 45 + index * 35
            label(ax, 25, y + 12, name)
            end = 408 if index == 0 else (490 + index * 55 if fixed else 750)
            ax.add_patch(Rectangle((195, y), end - 195, 24, facecolor=BLUE, edgecolor="#8097a8"))
            if index == 0:
                ax.add_patch(Rectangle((390, y), 18, 24, facecolor=ORANGE, edgecolor="#c47c2a"))
                label(ax, 425, y + 12, "失败记日志" if fixed else "异常向上传播", size=11)
            elif fixed:
                ax.add_patch(Rectangle((end, y), 750 - end, 24, facecolor=GREEN, edgecolor="#6a9a80"))
                label(ax, end + 8, y + 12, "关闭已尝试", size=11)
            else:
                for x in range(430, 740, 45):
                    ax.plot([x, x + 14], [y + 3, y + 21], color="#9daebc", linewidth=2)
                label(ax, 207, y + 12, "关闭未调用", size=11)
        if fixed:
            label(ax, 195, top + 156, "缓冲区与队列各自异常也单独记录；driver 最后断开 Ray。", size=11)
    label(ax, 25, 486, "蓝条：等待清理；橙块：清理报错；绿条：后续关闭已尝试。", size=12)
    label(ax, 25, 518, "调用已尝试 ≠ 物理资源已释放；卡住不返回、强制杀进程仍需另外处理。", size=12)
    save(fig, "failure-cleanup-order")


if __name__ == "__main__":
    main()
