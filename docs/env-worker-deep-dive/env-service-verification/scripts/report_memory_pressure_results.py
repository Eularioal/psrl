"""Plot complete matched pressure comparisons with explicit timing boundaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE.parent / "experiments"
ROOT = BASE / "results/vision-memory-cleanup-20261202"
ARMS = ("episode_static", "command_static", "command_elastic")
plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 13})
fig, ax = plt.subplots(figsize=(10, 6))
data = {}
labels = []
for group, (case, pressure) in enumerate((("g20-2", 0), ("p80-2", 80), ("p84-2", 84))):
    comparison = json.loads((ROOT / case / "comparison.json").read_text())
    values = comparison["arms"]
    assert all(values[name]["complete_workload"] and values[name]["status"] == "complete" for name in ARMS)
    assert all(values[name]["work"] == values[ARMS[0]]["work"] for name in ARMS)
    data[case] = comparison
    for offset, name in enumerate(ARMS):
        value = values[name]
        y = group * 4 + offset
        init = value["initialization_s"]
        train = value["training_s"]
        cleanup = value["launch_to_cleanup_s"] - init - train
        ax.barh(y, init, color="#b9cbd9", label="初始化" if y == 0 else None)
        ax.barh(y, train, left=init, color="#278c98", label="训练阶段" if y == 0 else None)
        ax.barh(y, cleanup, left=init + train, color="#e6a450", label="收尾" if y == 0 else None)
        ax.text(value["launch_to_cleanup_s"] + 18, y, f'{value["launch_to_cleanup_s"]:.0f}', va="center", fontsize=12)
        labels.append((y, f'{pressure} GiB  ' + ("Episode", "Command", "完整方案")[offset]))
    savings = comparison["dynamic_savings_pct"]["command_static"]["launch_to_cleanup_s"]
    ax.text(2140, group * 4 + 1, (f"快 {savings:.1f}%" if savings >= 0 else f"慢 {-savings:.1f}%"),
            va="center", ha="center", color="#16755e" if savings >= 0 else "#b73936", fontsize=14)
ax.set_yticks([v[0] for v in labels], [v[1] for v in labels])
ax.invert_yaxis()
ax.set_xlim(0, 2340)
ax.set_xticks([0, 500, 1000, 1500, 2000])
ax.set_xlabel("从启动到清理的总时间（秒）")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False)
ax.text(2140, -1.3, "完整 vs Command", ha="center", fontsize=11)
fig.suptitle("显存压力升高后，完整方案的收益更明显", fontsize=17)
fig.subplots_adjust(left=.22, right=.98, top=.80, bottom=.20)
fig.text(.05, .045, "每组2步，3环境＋3推理＋2训练卡，工作量相同。压力仅注入独立环境卡。\n同机顺序单次测量，零压力的初始化差异较大，尚不能断言普遍单调关系。", fontsize=12)
for extension in ("png", "svg"):
    fig.savefig(OUTPUT / f"memory-pressure-completed.{extension}", dpi=100)
(OUTPUT / "memory-pressure-completed.json").write_text(json.dumps(data, indent=2))
