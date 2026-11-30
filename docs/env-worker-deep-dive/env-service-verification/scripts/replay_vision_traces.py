"""Compare three pool strategies using paired phases from completed vision trajectories."""

import argparse
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path

from replay_partition_batches import POLICY, SLEEP_S, TICK_S, WAKE_AND_SYNC_S, Replay, Scenario

ARMS = {"episode_static": "fixed", "command_elastic": "resident"}
STRATEGIES = ("episode_static", "command_static", "command_elastic")


def read_profiles(arm_dir, expected):
    """Keep all five phases and session costs from each original trajectory together."""
    rows = [json.loads(path.read_text()) for path in arm_dir.glob("episodes/*/episode.json")]
    if len(rows) != expected or any(
        row["status"] != "complete"
        or len(row["queries"]) != 3
        or [command["mode"] for command in row["commands"]] != ["train", "verify"]
        for row in rows
    ):
        raise ValueError(f"Expected {expected!r} complete vision trajectories in {str(arm_dir)!r}.")
    rows.sort(key=lambda row: row["queries"][0]["started_at"])
    phases, sessions = [], []
    for row in rows:
        requests = [query["finished_at"] - query["started_at"] for query in row["queries"]]
        commands = [command["finished_at"] - command["admission"]["admitted_at"] for command in row["commands"]]
        setup = row["commands"][0]["started_at"] - row["queries"][0]["finished_at"]
        cleanup = row["finished_at"] - row["queries"][-1]["finished_at"]
        durations = (requests[0], commands[0], requests[1], commands[1], requests[2])
        if any(not math.isfinite(value) or value <= 0 for value in (*durations, setup, cleanup)):
            raise ValueError(f"Invalid timing in trajectory {row['uid']!r}.")
        phases.append(durations)
        sessions.append((setup, cleanup))
    first_request = rows[0]["queries"][0]["started_at"]
    observed = max(row["finished_at"] for row in rows) - first_request
    return phases, sessions, observed


def run_strategy(scenario, phases, sessions, strategy):
    """Report the final completion time and explain any simulated queueing."""
    replay = Replay(scenario, phases, strategy, session_times=sessions)
    result = replay.run()
    result["gpu_wait_count"] = sum(value > 0 for value in replay.env_wait)
    result["max_gpu_wait_s"] = max(replay.env_wait)
    return result


def plot_sweep(report, output):
    """Draw the paired comparisons with a shared time axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    chinese = font_manager.FontProperties(fname=font, size=12) if font.is_file() else None
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.8), sharey=True)
    labels = ("Episode 静态", "Command 静态", "完整方案")
    colors = ("#A4490D", "#3558AA", "#00796D")
    for ax, profile, title in zip(axes, ARMS, ("输入 A：较快的实测轨迹", "输入 B：较慢的实测轨迹"), strict=True):
        rows = [row for row in report["sweeps"] if row["profile"] == profile]
        caps = [row["scenario"]["env_concurrency"] for row in rows]
        for strategy, label, color in zip(STRATEGIES, labels, colors, strict=True):
            ax.plot(
                caps,
                [row["strategies"][strategy]["batch_s"] for row in rows],
                color=color,
                marker="o",
                linewidth=2.2,
                label=label,
            )
        ax.set(xticks=caps, xlim=(17, 3), ylim=(0, 1350))
        ax.set_xlabel("每张环境卡的准入名额", fontproperties=chinese)
        ax.set_title(title, fontproperties=chinese)
        ax.grid(axis="y", color="#D9E0E8", alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("收齐 40 条轨迹并清理（秒）", fontproperties=chinese)
    fig.suptitle("视觉轨迹 CPU 回放：环境池容量如何影响完成时间", y=0.96, fontproperties=chinese, fontsize=16)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        frameon=False,
        prop=chinese,
    )
    fig.text(
        0.5,
        0.025,
        "同一面板内三组共用 40 条轨迹。仿真从首个请求计至最后一次清理。",
        ha="center",
        fontproperties=chinese,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.16, top=0.76, wspace=0.14)
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=100)
    plt.close(fig)


def main(args):
    """Check observed timing, then vary only the available environment capacity."""
    protocol = json.loads((args.case / "protocol.json").read_text())
    arms = json.loads((args.case / "status.json").read_text())["arms"]
    layout = protocol["gpu_layout"]
    expected = protocol["expected"]["trajectories"]
    original_cap = protocol["dedicated_cap"]
    recorded_budget = protocol["env_gpu_memory_mib"] / 1024
    if recorded_budget != int(recorded_budget):
        raise ValueError("This replay expects a whole GiB environment reservation.")
    report = {
        "case": str(args.case),
        "measurement": "First model request to last episode cleanup. Excludes PSRL optimizer and job startup.",
        "tick_s": TICK_S,
        "partition_policy": POLICY,
        "transition_cost_s": {"sleep": SLEEP_S, "wake_and_sync": WAKE_AND_SYNC_S},
        "inputs": {},
        "sweeps": [],
        "sharing_sensitivity": {},
    }
    for arm, mode in ARMS.items():
        if not arms[arm]["work_verified"] or not arms[arm]["physical_release_verified"]:
            raise ValueError(f"Arm {arm!r} must have completed its workload and cleanup.")
        phases, sessions, observed = read_profiles(args.case / arm / mode, expected)
        data = {
            "observed_s": observed,
            "session_setup_median_s": statistics.median(setup for setup, _ in sessions),
            "session_cleanup_median_s": statistics.median(cleanup for _, cleanup in sessions),
        }
        report["inputs"][arm] = data
        for cap in (original_cap, 12, 8, 4):
            scenario = Scenario(
                name=f"vision_cap_{cap}",
                replicas=len(layout["rollout"]),
                environment_gpus=len(layout["dedicated_environment"]),
                trajectories=expected,
                model=protocol["model"],
                bench="CIFAR-10+COCO",
                model_budget_gib=43,
                env_memory_gib=int(recorded_budget),
                env_concurrency=cap,
            )
            pair = {strategy: run_strategy(scenario, phases, sessions, strategy) for strategy in STRATEGIES}
            report["sweeps"].append({"profile": arm, "scenario": asdict(scenario), "strategies": pair})
            if cap == original_cap:
                data.update(
                    without_session_lifecycle_s=run_strategy(scenario, phases, None, arm)["batch_s"],
                    replay_s=pair[arm]["batch_s"],
                    relative_error_pct=100 * (pair[arm]["batch_s"] / observed - 1),
                )
        report["sharing_sensitivity"][arm] = []
        for row in report["sweeps"]:
            if row["profile"] != arm or row["scenario"]["env_concurrency"] == original_cap:
                continue
            stressed = Scenario(**(row["scenario"] | {"shared_slowdown": 2}))
            report["sharing_sensitivity"][arm].append(
                {
                    "environment_slots_per_gpu": stressed.env_concurrency,
                    "shared_slowdown": stressed.shared_slowdown,
                    "command_static_s": row["strategies"]["command_static"]["batch_s"],
                    "command_elastic": run_strategy(stressed, phases, sessions, "command_elastic"),
                }
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.figure:
        plot_sweep(report, args.figure)
    print(json.dumps(report["inputs"], indent=2))
    for row in report["sweeps"]:
        print(
            row["profile"],
            row["scenario"]["env_concurrency"],
            {
                strategy: (result["batch_s"], result["gpu_wait_count"], result["placements"])
                for strategy, result in row["strategies"].items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Output stem for the PNG and SVG sweep plot.")
    main(parser.parse_args())
