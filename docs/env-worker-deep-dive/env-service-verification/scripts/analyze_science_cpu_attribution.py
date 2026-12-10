"""Summarize CPU-only preparation interventions and sampled syscall attribution."""

import argparse
import datetime
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo


def load(path):
    return json.loads(path.read_text())


def phases(root):
    rows = []
    assert load(root / "status.json")["status"] == "complete"
    assert load(root / "status.json")["containers_released"]
    for path in sorted(root.glob("round-*.json")):
        data = load(path)
        samples = [row["phases"][0] for row in data["commands"]]
        assert all(row["status"] == "complete" and not row["cuda_initialized"] for row in data["commands"])
        row = {"file": path.name, "parallel": data["parallel"], "quota": data["cpu_quota"],
               "mode": data.get("dependency_mode", "shared"), "count": len(samples),
               "batch_s": data["batch_s"], "import_wall_s": statistics.mean(p["wall_s"] for p in samples),
               "import_cpu_s": statistics.mean(p["cpu_s"] for p in samples)}
        throttles = []
        for phase in samples:
            values = []
            for when in ("before", "after"):
                raw = phase[when]["files"]["/sys/fs/cgroup/cpu/cpu.stat"]
                assert isinstance(raw, str), "Missing quota evidence is not zero."
                values.append(dict(line.split() for line in raw.splitlines()))
            throttles.append((int(values[1]["throttled_time"]) - int(values[0]["throttled_time"])) / 1e9)
        row["mean_container_throttle_s"] = statistics.mean(throttles)
        rows.append(row)
    return rows


def traces(root):
    rows = []
    zone = ZoneInfo("Asia/Shanghai")
    for path in sorted((root / "raw-local").glob("*.strace")):
        sample = load(path.with_name(path.stem + "-0.json"))["phases"][0]
        start, end = sample["before"]["at"], sample["after"]["at"]
        date = datetime.datetime.fromtimestamp(start, zone).strftime("%Y-%m-%d ")
        totals = defaultdict(lambda: {"count": 0, "seconds": 0.0})
        lines = path.read_text().splitlines()
        main_pid = lines[0].split()[0]
        for line in lines:
            match = re.match(r"(\d+) (\d+:\d+:\d+\.\d+) (\w+)\((.*) <([\d.]+)>$", line)
            if not match or match[1] != main_pid:
                continue
            at = datetime.datetime.strptime(date + match[2], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=zone).timestamp()
            if not start <= at <= end:
                continue
            totals[match[3]]["count"] += 1
            totals[match[3]]["seconds"] += float(match[5])
        rows.append({"file": path.name, "import_wall_s": sample["wall_s"], "import_cpu_s": sample["cpu_s"],
                     "main_pid": main_pid, "syscalls": dict(totals),
                     "scope": "Main traced thread, calls beginning within import interval; tracing affects timing."})
    return rows


def plot(record, output):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.9), dpi=100)
    fig.subplots_adjust(left=.12, right=.96, top=.80, bottom=.20, hspace=.8)
    fig.text(.03, .95, "准备变慢：主要线索落在依赖文件访问", fontproperties=font, fontsize=16)
    fig.text(.03, .895, "真实容器、同一 PyTorch／CIFAR＋COCO 输入；全程没有 GPU 计算。",
             fontproperties=font, fontsize=11)
    groups = [(8, 2), (16, 2), (16, 8)]
    wall, cpu = [], []
    for p, c in groups:
        selected = [r for r in record["quota"] if r["parallel"] == p and r["quota"] == c]
        wall.append(statistics.mean(r["import_wall_s"] for r in selected))
        cpu.append(statistics.mean(r["import_cpu_s"] for r in selected))
    ax = axes[0]
    ax.bar([x-.15 for x in range(3)], wall, .3, label="导入经过时间", color="#d68a51")
    ax.bar([x+.15 for x in range(3)], cpu, .3, label="进程实际 CPU 时间", color="#428db0")
    for i, (w, c) in enumerate(zip(wall, cpu)):
        ax.text(i-.15, w+.12, f"{w:.2f}", ha="center", fontsize=11)
        ax.text(i+.15, c+.12, f"{c:.2f}", ha="center", fontsize=11)
    ax.set_xticks(range(3), ["8 并发／2 CPU", "16 并发／2 CPU", "16 并发／8 CPU"], fontproperties=font)
    ax.set_ylim(0, 11)
    ax.legend(prop=font, frameon=False, loc="upper left", ncol=2, fontsize=10)
    ax.set_title("① 配额干预：增加 CPU 额度，导入仍明显偏慢", fontproperties=font, fontsize=12, loc="left")
    rows = record["local"]
    ax = axes[1]
    vals = [r["import_wall_s"] for r in rows]
    ax.bar(range(len(vals)), vals, color=["#d68a51", "#62a788", "#62a788", "#d68a51"])
    for i, value in enumerate(vals):
        ax.text(i, value+.12, f"{value:.2f}", ha="center", fontsize=11)
    ax.set_xticks(range(4), ["共享 A1", "本地 B1", "本地 B2", "共享 A2"], fontproperties=font)
    ax.set_ylim(0, max(vals)*1.22)
    ax.set_title("② 访问位置干预：固定 16 并发、2 CPU，只移动 PyTorch 包文件",
                 fontproperties=font, fontsize=12, loc="left")
    for ax in axes:
        ax.set_ylabel("秒／进程", fontproperties=font)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.text(.03, .11, "本地副本逐文件核对哈希；动态库仍从原共享路径加载。每轮 16 次准备。",
             fontproperties=font, fontsize=11)
    fig.text(.03, .05, "本图定位准备阶段原因；历史完整训练增加的 38.35 秒仍需端到端配对归因。",
             fontproperties=font, fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(output.with_suffix("." + extension))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    record = {"quota": phases(args.results / "science-cpu-attribution-20261208-r1"),
              "trace": traces(args.results / "science-cpu-trace-20261208-r1"),
              "local": phases(args.results / "science-cpu-local-20261208-r1")}
    target = args.results / "science-cpu-local-20261208-r1/attribution-analysis.json"
    target.write_text(json.dumps(record, indent=2) + "\n")
    plot(record, Path(__file__).resolve().parents[3] / "_static/img/science-cpu-attribution")
    print(json.dumps({key: value for key, value in record.items() if key != "trace"}, indent=2))
