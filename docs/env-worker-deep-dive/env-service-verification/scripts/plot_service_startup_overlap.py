"""Explain parameter service readiness and independent data preparation on one timeline."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), dpi=100, sharex=True)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.81, bottom=0.25, hspace=0.65)
    for ax, parallel in zip(axes, (False, True)):
        data_start, end = (0, 15) if parallel else (14, 29)
        ax.barh(1, 14, color="#3e82ab", height=0.5)
        ax.barh(0, 15, left=data_start, color="#4f9b7b", height=0.5)
        ax.text(7, 1, "参数服务启动 14 秒", color="white", ha="center", va="center", fontsize=12)
        ax.text(data_start + 7.5, 0, "tokenizer＋数据 15 秒", color="white", ha="center", va="center", fontsize=12)
        ax.axvline(end, color="#d87c39", linewidth=1.5, linestyle="--")
        ax.text(end + 0.3, 0.4, f"两项就绪\n{end} 秒", fontsize=12, color="#9a5421")
        ax.set(yticks=[1, 0], yticklabels=["参数服务", "数据准备"], ylim=(-0.6, 1.6), xlim=(0, 34))
        title = "修改后：同时准备，保留就绪检查" if parallel else "修改前：等待服务完成，再准备数据"
        ax.set_title(title, loc="left", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1].set_xlabel("从提交参数服务启动开始计时（秒）", fontsize=12)
    fig.suptitle("启动优化：减少串行等待，不跳过服务就绪", fontsize=17, y=0.97)
    fig.text(0.04, 0.88, "教学算例，尚非本轮提速实测。只画这两项准备，不含全部初始化。", fontsize=12)
    fig.text(0.04, 0.13, "SMG 收到端口的未来结果，Ray 等端口真正返回后才创建网关。", fontsize=12)
    fig.text(0.04, 0.075, "模型初始化前仍确认服务启动成功，启动失败会向上报错。", fontsize=12)
    fig.text(0.04, 0.02, "同一工作量：串行 14＋15＝29 秒，重叠 max(14, 15)＝15 秒。", fontsize=12)
    target = Path(__file__).resolve().parents[2] / "experiments/service-startup-overlap"
    for suffix in (".png", ".svg"):
        fig.savefig(target.with_suffix(suffix))
    plt.close(fig)


if __name__ == "__main__":
    main()
