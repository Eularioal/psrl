"""Illustrate configured deadline overlap without predicting execution duration."""

from draw_docker_mechanisms import BLUE, GREEN, ORANGE, box, canvas, label, save
from matplotlib import font_manager
from matplotlib import pyplot as plt


def main():
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    fig, ax = canvas("期限预检：哪些必须拒绝，哪些只应预警？")
    label(ax, 25, 64, "上限情景：一次等待 600 秒，两条顺序命令各 240 秒，非耗时预测。", size=11)
    for y, limit, caption in [(140, 720, "总限 720s"), (292, 1200, "总限 1200s")]:
        label(ax, 25, y + 22, caption, size=12)
        box(ax, 140, y, 300, 65, BLUE, "一次资源等待", "上限 600s")
        box(ax, 440, y, 120, 65, ORANGE, "命令 1", "上限 240s")
        box(ax, 560, y, 120, 65, ORANGE, "命令 2", "上限 240s")
        x = 140 + limit / 2
        ax.plot([x, x], [y - 18, y + 77], color="#b64a47", lw=2)
        label(ax, x - 30, y - 30, "总期限", size=11)
    label(ax, 140, 235, "720 - 600 - 480 = -360s → 预警，三个上限无法全用满", size=11)
    box(ax, 680, 292, 60, 65, GREEN, "余量", "120s")
    label(ax, 140, 386, "1200 - 600 - 480 = 120s → 仍需模型请求、启动与其他等待", size=11)
    label(ax, 25, 438, "拒绝：期限非正数／非有限值，或报告期限与实际代码不一致。", size=12)
    label(ax, 25, 478, "预警：允许的等待与执行上限挤占总期限，不自动改任何组的配置。", size=12)
    label(ax, 25, 522, "累计轨迹数不能当作并发量，预检不凭空预测排队波数或成功率。", size=12)
    save(fig, "partition-budget-preflight")


if __name__ == "__main__":
    main()
