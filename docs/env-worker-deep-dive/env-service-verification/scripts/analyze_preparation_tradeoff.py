"""Audit existing preparation regressions without running containers or GPUs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def occupancy(intervals, start, end):
    """Integrate observed intervals within one common wall clock window."""
    events = sorted([(a, 1) for a, b in intervals] + [(b, -1) for a, b in intervals])
    active, previous = 0, start
    histogram = defaultdict(float)
    for at, delta in events:
        assert start <= at <= end
        histogram[active] += at - previous
        active += delta
        assert active >= 0
        previous = at
    histogram[active] += end - previous
    assert active == 0
    assert abs(sum(histogram.values()) - (end - start)) < 1e-5
    return {"mean": sum(n * seconds for n, seconds in histogram.items()) / (end - start),
            "peak": max(histogram), "seconds_by_count": dict(sorted(histogram.items()))}


def analyze(results):
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(results))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    old = results / "science-common-todo-20261207-r1"
    new = results / "rollout-contract-repair-20261209-r3/supervisor/study/policy_acceptance-2"
    protocol = read(old / "protocol.json")
    rows = []
    for label, folder in [(name, old / name) for name in (
        "env_full_warm", "env_full_prepared", "env_full")
    ] + [("current_env_full", new / "env_full")]:
        status = read(folder / "status.json")
        settings = read(folder / "tools.json")
        commands = [e for e in read(folder / "pool-events.json")["events"] if e.get("event") == "command"]
        assert status["status"] == "complete" and status["physical_release"]
        assert len(commands) == 128 and status["steps"] == 2
        samples, imports = defaultdict(list), []
        for command in commands:
            admission, result = command["admission"], command["result"]
            phases = {p["phase"]: p for p in result["phases"]}
            prepared = "gpu_admission_wait" in phases
            assert prepared == settings["cpu_prepare"]
            slot_s = command["finished_at"] - command["pool_entered_at"]
            external_wait = 0 if prepared else admission["admitted_at"] - admission["requested_at"]
            residual = slot_s - result["task_wall_s"] - external_wait
            assert residual >= 0
            values = {"slot_s": slot_s, "program_s": result["task_wall_s"],
                      "program_external_admission_s": external_wait, "outside_program_residual_s": residual,
                      "gpu_holding_s": admission["released_at"] - admission["admitted_at"],
                      "import_s": phases["torch_import"]["elapsed_s"],
                      "program_internal_wait_s": phases.get("gpu_admission_wait", {}).get("elapsed_s", 0)}
            assert abs(values["program_s"] + external_wait + residual - slot_s) < 1e-6
            for name, value in values.items():
                samples[name].append(value)
            origin = result["prepared_monotonic_s"] - result["preparation_s"]
            imports.append((origin + phases["torch_import"]["started_s"],
                            origin + phases["torch_import"]["finished_s"]))
        start = min(c["pool_entered_at"] for c in commands)
        end = max(c["finished_at"] for c in commands)
        slots = occupancy([(c["pool_entered_at"], c["finished_at"]) for c in commands], start, end)
        holding = occupancy([(c["admission"]["admitted_at"], c["admission"]["released_at"])
                             for c in commands], start, end)
        import_counts = occupancy(imports, min(a for a, b in imports), max(b for a, b in imports))
        rows.append({"label": label, "source": str(folder.relative_to(results)), "commands": len(commands),
                     "pool_slots": settings["pool_slots"], "cpu_prepare": settings["cpu_prepare"],
                     "total_s": status["finished_at"] - status["started_at"],
                     "command_mean": {k: mean(v) for k, v in samples.items()},
                     "tool_window_s": end - start, "slot_occupancy": slots,
                     "gpu_reservations": holding, "torch_import_concurrency": import_counts})
    attribution = read(results / "science-cpu-local-20261208-r1/attribution-analysis.json")
    quota = []
    for parallel, cpus in [(8, 2), (16, 2), (16, 8)]:
        selected = [r for r in attribution["quota"] if r["parallel"] == parallel and r["quota"] == cpus]
        assert len(selected) == 2
        quota.append({"parallel": parallel, "cpu_quota": cpus, "repeats": len(selected),
                      **{k: mean(r[k] for r in selected) for k in ("batch_s", "import_wall_s", "import_cpu_s")}})
    return {"rows": rows, "quota_intervention": quota, "local_intervention": attribution["local"],
            "old_conditions": protocol["comparison_conditions"], "input_sha256": hashes,
            "limits": ["Analysis of existing runs, not a new controlled performance experiment.",
                       "Residual includes uninstrumented setup, launch, control and cleanup, not only Docker.",
                       "Prepared program duration includes its activation wait, ordinary duration does not.",
                       "Slot observations exclude pool startup and reset outside the operation callback.",
                       "GPU reservations measure admission budget, not hardware utilization.",
                       "The current eight-container run differs from the historical sixteen-container run."]}


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font_path = "/usr/share/fonts/google-droid/DroidSansFallback.ttf"
    matplotlib.font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": FontProperties(fname=font_path).get_name(), "font.size": 12})
    rows = data["rows"][:2]
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=100)
    colors = ["#4698c2", "#dfba69", "#c58d98"]
    left = [0., 0.]
    for key, label, color in zip(
        ["program_s", "program_external_admission_s", "outside_program_residual_s"],
        ["程序内部计时", "程序外 GPU 准入等待", "其余启动、控制与回收等"], colors):
        values = [r["command_mean"][key] for r in rows]
        ax.barh([0, 1], values, left=left, height=.42, color=color, label=label)
        for i, value in enumerate(values):
            if value > .5:
                ax.text(left[i] + value / 2, i, f"{value:.2f}", ha="center", va="center")
        left = [a + b for a, b in zip(left, values)]
    for i, row in enumerate(rows):
        ax.text(left[i] + .25, i, f"{left[i]:.2f}", va="center")
    ax.set_yticks([0, 1], ["预热＋原执行", "预热＋准备前移"])
    ax.invert_yaxis()
    ax.set_xlim(0, 28)
    ax.set_xlabel("每条命令占容器执行槽的平均时间（秒）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.03, .95, "持卡缩短了，容器执行槽却被占用更久", fontsize=17)
    fig.text(.03, .88, "历史同轮：1.5B / 8×H20 / CIFAR＋COCO / 每组2步、128命令", fontsize=11)
    fig.text(.03, .82, "16容器，每容器2 CPU / 8 GiB，独立卡每卡2命令，各运行一次。", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.03, .34), frameon=False, ncol=2, fontsize=11)
    fig.text(.03, .17, "平均持卡 13.44 → 8.99 秒，整组 318.93 → 357.28 秒。", fontsize=12)
    fig.text(.03, .10, "分阶段的蓝段内含2.09秒就绪后等待，原路径的准入等待在黄色段。", fontsize=11)
    fig.text(.03, .04, "红段为扣除已记录区间后的余量，旧日志尚未分清具体控制调用成本。", fontsize=11)
    fig.subplots_adjust(left=.25, right=.97, top=.72, bottom=.46)
    for suffix in ("png", "svg"):
        fig.savefig(output.with_suffix(f".{suffix}"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    data = analyze(args.results)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    if args.figure:
        plot(data, args.figure)
    for row in data["rows"]:
        print(row["label"], {k: round(v, 3) for k, v in row["command_mean"].items()})


if __name__ == "__main__":
    main()
