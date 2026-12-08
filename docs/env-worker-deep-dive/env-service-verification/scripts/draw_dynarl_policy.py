"""Illustrate the DynaRL donor test and candidate throughput comparison."""

from draw_docker_mechanisms import BLUE, ORANGE, box, canvas, label, save
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


def main():
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    fig, ax = canvas("DynaRL Algorithm 1 怎样选出借卡数量")
    label(ax, 25, 63, "教学示意 · 初始 3 张推理卡、3 张环境卡，训练卡固定。", size=12)
    label(ax, 25, 107, "① 识别可让出资源的一侧", size=14)
    for i in range(3):
        x = 25 + i * 145
        box(ax, x, 132, 132, 78, BLUE, f"推理卡 {i + 1}", "窗口均值 10%")
    box(ax, 464, 132, 311, 78, ORANGE, "环境命令等待 GPU", "3/3 副本低于 20%，超过 80% 门槛")
    label(ax, 25, 255, "② 逐个计算吞吐，选择瓶颈吞吐最高的分法", size=14)
    label(ax, 28, 298, "推理＋环境", size=12)
    label(ax, 189, 298, "推理", size=12)
    label(ax, 291, 298, "环境", size=12)
    label(ax, 387, 298, "较慢环节（等效轨迹／秒）", size=12)
    for y, n, m, infer, env, rate in [
        (330, 3, 3, 4, 1, 1),
        (382, 2, 4, 3, 2.5, 2.5),
        (434, 1, 5, 1, 4, 1),
    ]:
        color = "#218768" if n == 2 else "#718da6"
        label(ax, 30, y + 14, f"{n}＋{m}")
        label(ax, 190, y + 14, str(infer))
        label(ax, 292, y + 14, str(env))
        ax.add_patch(Rectangle((394, y), rate * 78, 28, color=color))
        label(ax, 405 + rate * 78, y + 14, f"{rate:g}" + ("   借 1 张" if n == 2 else ""), size=11)
    label(ax, 25, 501, "同一轨迹需 3 次模型请求和 2 条 GPU 命令，分别换算到同一吞吐单位。", size=11)
    label(ax, 25, 527, "再借一张会把瓶颈移到推理。实际交接由共同的排空与物理归还流程执行。", size=11)
    save(fig, "dynarl-policy-decision")


if __name__ == "__main__":
    main()
