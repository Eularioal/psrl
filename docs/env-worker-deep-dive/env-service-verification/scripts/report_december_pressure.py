"""Render completed December pressure comparisons from audited JSON results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE.parent / "experiments"
CASES = [
    ("20组 · 4环境2推理 · 10步首轮", "vision-pressure-g20-e4r2-repair-20261202/g20-10"),
    ("20组 · 4环境2推理 · 2步重复", "vision-pressure-g20-e4r2-repeat-20261202/g20-2"),
    ("20组 · 4环境2推理 · 10步重复", "vision-pressure-g20-e4r2-repeat-20261202/g20-10"),
    ("40组 · 3环境3推理 · 10步首轮", "vision-pressure-g40-repair-20261202/g40-10"),
    ("40组 · 3环境3推理 · 2步重复", "vision-pressure-g40-repeat-20261202/g40-2"),
    ("40组 · 3环境3推理 · 10步重复", "vision-pressure-g40-repeat-20261202/g40-10"),
]
plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(10, 6.5))
rows = []
for index, (label, case) in enumerate(CASES):
    arms = json.loads((BASE / "results" / case / "comparison.json").read_text())["arms"]
    method = arms["command_elastic"]
    assert all(a["complete_workload"] and a["work"] == method["work"] for a in arms.values())
    row = {"label": label, "source": case, "arms": arms}
    rows.append(row)
    for offset, reference, color in [(-0.17, "episode_static", "#2877aa"), (0.17, "command_static", "#e08a2e")]:
        value = 100 * (1 - method["launch_to_cleanup_s"] / arms[reference]["launch_to_cleanup_s"])
        ax.barh(index + offset, value, height=0.3, color=color,
                label=("相对 Episode 静态" if offset < 0 else "相对 Command 静态") if index == 0 else None)
        ax.text(value + 0.6, index + offset, f"{value:.2f}%", va="center", fontsize=12)
ax.set_yticks(range(len(CASES)), [row[0] for row in CASES])
ax.invert_yaxis()
ax.set_xlim(0, 52)
ax.set_xlabel("完整方案节省的启动至清理时间（%）")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=12)
fig.suptitle("压力对照已配齐：40组下增量较大，4＋2重复接近持平", fontsize=16)
fig.subplots_adjust(left=0.36, right=0.97, top=0.84, bottom=0.18)
fig.text(0.03, 0.035, "每根柱按同节点、同工作量配对。首轮与重复轮节点和顺序不同。\n所有分区另有2张训练卡。图示18个策略作业全部完成。", fontsize=11)
for ext in ("png", "svg"):
    fig.savefig(OUTPUT / f"december-pressure-completed.{ext}", dpi=100)
(OUTPUT / "december-pressure-completed.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
print("| 场景 | Episode秒 | Command秒 | 完整秒 | 相对Episode减少 | 相对Command减少 |")
print("|---|---:|---:|---:|---:|---:|")
for row in rows:
    arms = row["arms"]
    e, c, f = [arms[a]["launch_to_cleanup_s"] for a in ("episode_static", "command_static", "command_elastic")]
    print(f'| {row["label"]} | {e:.2f} | {c:.2f} | {f:.2f} | {100*(1-f/e):.2f}% | {100*(1-f/c):.2f}% |')
