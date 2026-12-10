"""Explain the real vocabulary mismatch with adversarial CPU sampling scores."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def main(output):
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 8))
    ax.axis("off")

    def text(x, y, value, size=12, color="#23374d"):
        ax.text(x, y, value, fontproperties=font, fontsize=size, color=color)

    text(.15, 7.5, "模型输出位置，比 tokenizer 定义的 token 更多", 16)
    text(.15, 6.95, "实测配置：151,936 个输出位置；合法 ID 为 0 至 151,664。", 12)
    ax.add_patch(Rectangle((.25, 5.65), 6.35, .85, color="#3a7db4"))
    ax.add_patch(Rectangle((6.6, 5.65), 3.15, .85, color="#d48e3c"))
    text(.48, 6.1, "151,665 个已定义 token", 13, "white")
    text(.48, 5.8, "包括文本与特殊 token", 11, "white")
    text(6.8, 6.1, "271 个未定义位置", 12, "white")
    text(6.8, 5.8, "包含报错 ID 151897", 11, "white")
    text(.15, 5.15, "示意宽度不按数量比例。271 = 151,936 - 151,665。", 11)
    text(.15, 4.6, "同一份 CPU 构造分数：合法 ID 42 得 5 分，ID 151897 得 100 分。", 11.5)
    text(.2, 3.97, "旧路径", 13, "#ad3d44")
    ax.add_patch(Rectangle((1.5, 3.2), 8.2, .95, color="#fae2df"))
    text(1.75, 3.75, "选出 ID 151897 → 拼入下一轮上下文", 12)
    text(1.75, 3.4, "输入校验发现编号超出词表 → 整组退出", 12)
    text(.2, 2.6, "修复后", 13, "#187459")
    ax.add_patch(Rectangle((1.5, 1.82), 8.2, .95, color="#dceddf"))
    text(1.75, 2.38, "采样前屏蔽未定义位置 → ID 151897 的概率为 0", 12)
    text(1.75, 2.02, "选出合法 ID 42 → 下一轮输入校验通过", 12)
    text(.15, 1.22, "所有策略共用修复；保留特殊 token，迁移续写使用同一集合。", 12)
    text(.15, .65, "启动前核词表与模型尺寸；运行时核输入/输出并留存失败请求。", 11.5)
    text(.15, .15, "词表数量来自实际模型；分数为 CPU 故障回归构造，不是历史 GPU logits。", 10.5)
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.02)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"science-token-contract.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
