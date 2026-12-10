"""Explain total preparation jobs versus the simultaneous preparation limit."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

FONT = FontProperties(fname='/usr/share/fonts/google-droid/DroidSansFallback.ttf')
OUT = Path(__file__).resolve().parents[3] / '_static/img'


def main():
    fig, ax = plt.subplots(figsize=(8, 5.8), dpi=100)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 800), ylim=(580, 0))
    ax.axis('off')

    def text(x, y, value, size=12, **kw):
        ax.text(x, y, value, fontproperties=FONT, fontsize=size, va='center', **kw)

    def jobs(y, numbers, color):
        for slot, number in enumerate(numbers):
            x = 35 + slot * 91
            ax.add_patch(Rectangle((x, y), 78, 32, facecolor=color, edgecolor='white'))
            text(x+39, y+16, f'P{number}', 11, ha='center')

    text(25, 26, '16 次准备＝16 份独立工作；8／16 并发＝同时放行多少份', 15)
    text(25, 62, '实际诊断：8 份 CIFAR-10＋8 份 COCO；容器已提前建好。')
    text(25, 100, '每份工作 P1…P16：新 Python 进程导入 PyTorch，读取 CPU 输入，然后退出。', 11)
    text(25, 128, '本轮只截取命令的准备阶段：0 条 GPU 命令、0 次模型请求、0 个策略训练 step。', 11)

    text(25, 171, 'A　并发上限 8：先放行 P1～P8，另外 8 份等待', 13)
    jobs(194, range(1, 9), '#80b9d0')
    jobs(231, range(9, 17), '#e2e6ea')
    text(35, 283, '接续示例：P3 完成 → P9 立即补上；其余 P1、P2、P4…P8 可以继续准备。', 11)
    text(35, 310, '每完成一份就补下一份，直到这 16 份全部结束。', 11)

    text(25, 355, 'B　并发上限 16：允许 P1～P16 一起推进', 13)
    jobs(378, range(1, 9), '#80b9d0')
    jobs(415, range(9, 17), '#80b9d0')
    text(35, 467, '总工作仍为 16 份；每个进程各自导入依赖，可能同时访问相同文件。', 11)
    text(25, 513, '计时：单份导入＝该进程开始至导入结束；整批＝开始提交至 16 份全完成。', 11)
    text(25, 550, '蓝色＝已放行准备；灰色＝等待。P3 先完成是接续示意，实际顺序随运行变化。', 11)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'science-preparation-batch.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    main()
