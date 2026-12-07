"""Draw measured policy-side waits and a concrete GPU-allocation decision example."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt


def main(args):
    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=str(args.font)).get_name(),
            "font.size": 12,
            "svg.fonttype": "path",
        }
    )
    data = json.loads(args.audit.read_text())["arms"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100, gridspec_kw={"height_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.17, right=0.96, top=0.79, bottom=0.17, hspace=0.78)
    fig.text(0.04, 0.95, "训练卡在等什么？先分清队列方向", fontsize=20, weight="bold")
    fig.text(0.04, 0.90, "上：历史同负载十步实测，排除初始化与清理；下：教学假设", fontsize=12)
    keys = ["episode_static", "command_static", "command_elastic", "rlinf_native_tools"]
    labels = ["Episode 静态", "Command 静态", "原完整方案", "RLinf 工具池"]
    colors = ["#b7c3d0", "#e7ac4a", "#258b81"]
    for i, key in enumerate(keys):
        t = data[key]["timing_totals"]
        wait = t["timing_s/wait_for_gen"]
        update = t["timing_s/update_actor"]
        other = t["timing_s/step"] - wait - update
        start = 0
        for j, v in enumerate([wait, other, update]):
            axes[0].barh(
                i,
                v,
                left=start,
                color=colors[j],
                height=0.65,
                label=["等待供样", "概率重算等", "策略更新"][j] if i == 0 else None,
            )
            if v > 180:
                axes[0].text(start + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=11)
            start += v
        axes[0].text(start + 30, i, f"{start:.0f} 秒", va="center", fontsize=11)
    axes[0].set_yticks(range(4), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 2750)
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.13, 1.02), frameon=False, fontsize=11)
    axes[0].set_xlabel("十步训练阶段累计时间 / 秒", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    cases = [("原配置", 100, 30), ("增加训练卡", 100, 15), ("提前供齐样本", 60, 30)]
    for i, (label, wait, compute) in enumerate(cases):
        ax.barh(i, wait, color=colors[0], height=0.6)
        ax.barh(i, compute, left=wait, color=colors[2], height=0.6)
        ax.text(wait / 2, i, f"等样本 {wait}s", ha="center", va="center", fontsize=11)
        ax.text(wait + compute / 2, i, f"{compute}s", ha="center", va="center", fontsize=11)
        ax.text(wait + compute + 2, i, f"完成于 {wait + compute}s", va="center", fontsize=11)
    ax.set_yticks(range(3), [c[0] for c in cases])
    ax.invert_yaxis()
    ax.set_xlim(0, 160)
    ax.set_xlabel("同一批次：从训练器开始等待起计时 / 秒", fontsize=11)
    fig.text(0.04, 0.035, "教学中假定加卡使训练时间减半且交接免费；真实增卡还要重组进程、迁移状态。", fontsize=11)
    for ext in ["png", "svg"]:
        fig.savefig(args.output.with_suffix("." + ext), facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--font", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
