"""Draw the corrected vision timing boundaries using illustrative durations."""

from draw_docker_mechanisms import BLUE, GREEN, GREY, ORANGE, box, canvas, label, save
from matplotlib import font_manager
from matplotlib import pyplot as plt


def main():
    font = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "svg.fonttype": "none"})
    fig, ax = canvas("视觉任务计时修复：工作没变，耗时归属更准确")
    label(ax, 25, 65, "教学假设：总工作 70 秒，忽略模块加载与 CUDA 探活等小项。", size=12)
    label(ax, 25, 108, "旧口径：torch 导入漏计，evaluate 整段都叫 compute", size=13)
    box(ax, 25, 132, 105, 85, GREY, "导入 10s", "未计入")
    box(ax, 132, 132, 640, 85, ORANGE, "所谓计算 60s", "读数据 20＋建模 5＋迭代 30＋保存 5")
    label(ax, 25, 259, "新口径：阶段分别记录，计算区间只覆盖迭代工作", size=13)
    for x, width, title, body, color in [
        (25, 105, "导入", "10s", BLUE),
        (132, 213, "数据读取", "20s", BLUE),
        (347, 53, "建模", "5s", BLUE),
        (402, 317, "迭代计算", "30s", GREEN),
        (721, 53, "保存", "5s", ORANGE),
    ]:
        box(ax, x, 283, width, 85, color, title, body)
    label(ax, 25, 406, "60 → 30 秒是口径纠正，任务总用时仍为 70 秒，不是提速。", size=12)
    label(ax, 25, 447, "阶段切换先等 CUDA 完成，把异步工作算回提交它的阶段。", size=12)
    label(ax, 25, 484, "阶段开始立即写日志，普通异常记录失败阶段并继续抛出。", size=12)
    label(ax, 25, 527, "计算仍包含 CPU 发起工作与同步等待，不等于纯 GPU 内核时间。", size=12)
    save(fig, "vision-phase-timing")


if __name__ == "__main__":
    main()
