"""Replay the final GPU tool and model turn with a single inference GPU loan."""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from statistics import mean, median, quantiles

TOOL_SLOTS = 4
LOAN_LIMITS = (0, 1, 2, 4, 8, 16, 32)
MARGIN_S = 0.25


@dataclass(frozen=True)
class Job:
    benchmark: str
    hold_s: float
    feedback_s: float
    reply_s: float


def read_profiles(source):
    acceptance = json.loads((source / "resource-acceptance.json").read_bytes())
    if not acceptance["accepted"]:
        raise ValueError("Expected a completed resource acceptance run.")
    arm = source / "dynarl_rollout"
    control = (arm / "env-control.json").read_bytes()
    events = json.loads(control)["events"]
    final_replies = defaultdict(list)
    for event in events:
        if event.get("component_service") == "rollout" and event.get("completed_tools") == 2:
            final_replies[(event["model_version"], event["session_id"])].append(event)
    digest = hashlib.sha256(control)
    profiles = defaultdict(list)
    for (version, identity), rows in final_replies.items():
        # Skip turns that changed allocation or had several engine segments.
        # Keep engine service separate from downstream trajectory publication.
        if version not in (1, 2) or len(rows) != 1:
            continue
        raw = (arm / "trajectories" / f"{identity}.json").read_bytes()
        trajectory = json.loads(raw)
        verify = trajectory["tools"][1]
        admission = verify["admission"]
        reply = rows[0]
        if (not admission["capacity_released"] or reply["started_at"] < verify["finished_at"]
                or trajectory["finished_at"] < reply["finished_at"]):
            continue
        hold_s = admission["released_at"] - admission["admitted_at"]
        reply_s = reply["finished_at"] - reply["started_at"]
        # Tool return and delivery are observable. The engine start can already
        # include gateway wait, so omit that gap and simulate the reply queue.
        feedback_s = verify["finished_at"] - admission["released_at"]
        if min(hold_s, reply_s) <= 0 or feedback_s < 0:
            raise ValueError("Invalid service times in the input trace.")
        job = Job(trajectory["task"]["benchmark"], hold_s, feedback_s, reply_s)
        profiles[version].append((admission["requested_at"], job))
        digest.update(raw)
    selected = {v: [j for _, j in sorted(rows, key=lambda row: row[0])] for v, rows in profiles.items()}
    second_release = next(e["at"] for e in events if e.get("training_released") == 2)
    # GPU 2 changed roles during the first version. Use the observed wake
    # interval as a fixed restoration cost in the counterfactual.
    donor = [e for e in events if e.get("gpu") == 2 and "state" in e and e["at"] < second_release]
    durations = {}
    for first_state, last_state in (("draining_shared", "borrowed"), ("restoring", "resident")):
        begin = None
        for event in donor:
            if event["state"] == first_state:
                begin = event["at"]
            if begin is not None and event["state"] == last_state:
                durations[last_state] = event["at"] - begin
                break
    return selected, durations["borrowed"], durations["resident"], digest.hexdigest()


def tool_plan(jobs, limit, start_s, restore_s):
    free = [0.0] * TOOL_SLOTS
    if limit:
        free.append(start_s)
    donor_end = start_s
    donor_jobs = 0
    tool_finish = []
    for job in jobs:
        slot = min(range(len(free)), key=free.__getitem__)
        done = free[slot] + job.hold_s
        tool_finish.append(done)
        if slot == TOOL_SLOTS:
            donor_jobs += 1
            donor_end = done
        free[slot] = done
        if donor_jobs == limit and len(free) > TOOL_SLOTS:
            free.pop()
    return tool_finish, donor_end + restore_s if limit else 0.0, donor_jobs


def completion(jobs, limit, start_s, restore_s, *, arrivals_follow_tools=True):
    tool_finish, back, count = tool_plan(jobs, limit, start_s, restore_s)
    arrivals = [
        at + job.feedback_s if arrivals_follow_tools else 0.0
        for at, job in zip(tool_finish, jobs, strict=True)
    ]
    free = [0.0, back]
    waits, finishes = [], []
    for i in sorted(range(len(jobs)), key=arrivals.__getitem__):
        slot = min(range(len(free)), key=free.__getitem__)
        begin = max(arrivals[i], free[slot])
        free[slot] = begin + jobs[i].reply_s
        waits.append(begin - arrivals[i])
        finishes.append(free[slot])
    return {
        "tool_done_s": max(tool_finish), "replies_done_s": max(finishes), "restored_s": back,
        "ready_s": max(max(tool_finish), max(finishes), back),
        "max_reply_queue_s": max(waits), "borrowed_commands": count,
    }


def select(jobs, start_s, restore_s, *, arrivals_follow_tools):
    limits = sorted({min(k, len(jobs)) for k in LOAN_LIMITS})
    estimates = {
        k: completion(jobs, k, start_s, restore_s, arrivals_follow_tools=arrivals_follow_tools)["ready_s"]
        for k in limits
    }
    best = min(limits, key=estimates.__getitem__)
    return best if estimates[0] - estimates[best] > MARGIN_S else 0


def service_scenarios(samples, medians):
    """Vary tool hold and reply times independently using calibration quartiles."""
    by_benchmark = {
        (bench, field): quantiles([getattr(j, field) for j in samples if j.benchmark == bench], n=4,
                                  method="inclusive")
        for bench in medians for field in ("hold_s", "reply_s")
    }
    return [
        {
            bench: replace(job, hold_s=by_benchmark[bench, "hold_s"][hold],
                           reply_s=by_benchmark[bench, "reply_s"][reply])
            for bench, job in medians.items()
        }
        for hold, reply in product(range(3), repeat=2)
    ]


def select_guarded(jobs, start_s, restore_s, reference):
    """Change the reference plan only if improvement survives every calibration scenario."""
    candidates = [limit for limit in LOAN_LIMITS if limit <= len(jobs[0]) and limit != reference]
    reference_times = [completion(rows, reference, start_s, restore_s)["ready_s"] for rows in jobs]
    gains = {
        limit: min(base - completion(rows, limit, start_s, restore_s)["ready_s"]
                   for rows, base in zip(jobs, reference_times, strict=True))
        for limit in candidates
    }
    best = max(candidates, key=gains.__getitem__)
    return best if gains[best] > MARGIN_S else reference


def sweep(profiles, startup, restore, *, guarded_feedback=False):
    medians = {}
    for bench in sorted({j.benchmark for j in profiles[1]}):
        rows = [j for j in profiles[1] if j.benchmark == bench]
        medians[bench] = Job(bench, *(median(getattr(j, key) for j in rows)
                                      for key in ("hold_s", "feedback_s", "reply_s")))
    scenarios = service_scenarios(profiles[1], medians) if guarded_feedback else ()
    records = []
    for size in (4, 8, 16, 32):
        for offset in range(0, len(profiles[2]) - size + 1, size):
            batch = profiles[2][offset:offset + size]
            for reply_factor in (1, 4, 8, 16):
                scaled = [replace(j, reply_s=j.reply_s * reply_factor) for j in batch]
                predicted = [replace(medians[j.benchmark], reply_s=medians[j.benchmark].reply_s * reply_factor)
                             for j in batch]
                guarded_inputs = [
                    [replace(rows[j.benchmark], reply_s=rows[j.benchmark].reply_s * reply_factor) for j in batch]
                    for rows in scenarios
                ]
                hold = mean(j.hold_s for j in predicted)
                reply = mean(j.reply_s for j in predicted)
                throughput_limit = size if min((TOOL_SLOTS + 1) / hold, 1 / reply) > min(
                    TOOL_SLOTS / hold, 2 / reply) else 0
                for restore_factor in (1, 4):
                    wake = restore * restore_factor
                    selected = {
                        "keep": 0,
                        "throughput": throughput_limit,
                        "throughput_one_command": min(throughput_limit, 1),
                        "transition_cost": select(predicted, startup, wake, arrivals_follow_tools=False),
                        "feedback": select(predicted, startup, wake, arrivals_follow_tools=True),
                    }
                    if guarded_feedback:
                        selected["guarded_feedback"] = select_guarded(
                            guarded_inputs, startup, wake, selected["transition_cost"]
                        )
                    measured = {name: {"limit": limit, **completion(scaled, limit, startup, wake)}
                                for name, limit in selected.items()}
                    oracle_s = min(completion(scaled, k, startup, wake)["ready_s"]
                                   for k in LOAN_LIMITS if k <= size)
                    records.append({"size": size, "offset": offset, "reply_factor": reply_factor,
                                    "restore_factor": restore_factor, "plans": measured, "oracle_s": oracle_s})
    return medians, records


def compare(records, control, *, treatment="feedback"):
    differences = [1 - r["plans"][treatment]["ready_s"] / r["plans"][control]["ready_s"] for r in records]
    return {
        "cases": len(records),
        "faster": sum(d > 1e-9 for d in differences),
        "slower": sum(d < -1e-9 for d in differences),
        "unchanged": sum(abs(d) <= 1e-9 for d in differences),
        "mean_percent_saved": mean(differences) * 100,
        "median_percent_saved": median(differences) * 100,
        "worst_percent_saved": min(differences) * 100,
    }


def explain_regressions(records, evaluation, medians, startup, restore):
    """Test which measured phase changes the ranking after decisions are complete."""
    results = []
    for case in records:
        plans = case["plans"]
        reference, chosen = (plans[name] for name in ("transition_cost", "guarded_feedback"))
        if chosen["ready_s"] <= reference["ready_s"]:
            continue
        batch = evaluation[case["offset"]:case["offset"] + case["size"]]
        gains = {}
        for use_actual_hold, use_actual_reply in product((False, True), repeat=2):
            jobs = [
                Job(
                    actual.benchmark,
                    (actual if use_actual_hold else medians[actual.benchmark]).hold_s,
                    (actual if use_actual_hold else medians[actual.benchmark]).feedback_s,
                    (actual if use_actual_reply else medians[actual.benchmark]).reply_s * case["reply_factor"],
                )
                for actual in batch
            ]
            wake = restore * case["restore_factor"]
            keep, change = (completion(jobs, row["limit"], startup, wake)["ready_s"] for row in (reference, chosen))
            fields = f"observed_hold_{use_actual_hold}_reply_{use_actual_reply}"
            gains[fields] = keep - change
        results.append({**{key: case[key] for key in ("size", "offset", "reply_factor", "restore_factor")},
                        "reference_limit": reference["limit"], "selected_limit": chosen["limit"],
                        "seconds_saved_after_phase_substitution": gains})
    return results


def plot(records, output):
    """Plot the observed benefit and regression in two feedback decisions."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), dpi=100, sharex=True)
    fig.subplots_adjust(left=.24, right=.96, top=.73, bottom=.18, hspace=.95)
    fig.text(.03, .95, "借推理卡做评分，评分完成后又需要推理", fontproperties=font, fontsize=16)
    fig.text(.03, .89, "两组日志回放示例。每组固定 8 条评分命令及其 8 个后续回复。",
             fontproperties=font, fontsize=11)
    for ax, (offset, factor, title) in zip(axes, [
        (0, 1, "① 实测回复时长｜考虑依赖后借卡接 1 条，整批早 2.19 秒"),
        (16, 4, "② 回复放大 4 倍｜多接 1 条推迟还卡，整批慢 0.33 秒"),
    ], strict=True):
        row = next(r for r in records if r["size"] == 8 and r["offset"] == offset
                   and r["reply_factor"] == factor and r["restore_factor"] == 1)
        for i, name in enumerate(("transition_cost", "feedback")):
            plan = row["plans"][name]
            ax.hlines(i, 0, plan["ready_s"], color="#c8d5db", linewidth=2)
            ax.barh(i, plan["restored_s"], color="#efa669", height=.26, zorder=2)
            ax.scatter(plan["tool_done_s"], i, marker="|", s=190, color="#306b9a", zorder=3)
            ax.scatter(plan["ready_s"], i, s=50, color="#34745e", zorder=4)
            ax.text(plan["ready_s"] + .25, i, f'{plan["ready_s"]:.2f}', fontsize=11, va="center")
            ax.text(.22, i+.26, f'借入卡接了 {plan["borrowed_commands"]} 条', fontproperties=font, fontsize=10)
        ax.set_title(title, fontproperties=font, loc="left", fontsize=12, pad=8)
        ax.set_yticks((0, 1), ("仅计交接成本", "再计工具依赖"), fontproperties=font)
        ax.set_ylim(1.5, -.36)
        ax.set_xlim(0, 20)
        ax.grid(axis="x", alpha=.22)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("从分卡决策开始计时（秒）", fontproperties=font, fontsize=11)
    legend = [
        Patch(color="#efa669", label="候选推理卡暂不可接回复"),
        Line2D([], [], marker="|", color="#306b9a", linestyle="none", markersize=10, label="最后一条工具归还"),
        Line2D([], [], marker="o", color="#34745e", linestyle="none", markersize=6, label="整批结束且卡复位"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.023, .865),
               frameon=False, prop=font, ncol=3)
    fig.text(.03, .025, "数据来自 Science GPU 日志，执行为 CPU 回放。上下两例使用不同的评估子批。",
             fontproperties=font, fontsize=10)
    for extension in (".png", ".svg"):
        fig.savefig(output.with_suffix(extension))
    plt.close(fig)


def run(source, output, *, guarded_feedback=False):
    profiles, startup, restore, input_hash = read_profiles(source)
    if len(profiles[1]) < 16 or len(profiles[2]) != 32:
        raise ValueError(f"Expected a fit step and 32 evaluation pairs, got {list(map(len, profiles.values()))!r}.")
    medians, cases = sweep(profiles, startup, restore, guarded_feedback=guarded_feedback)
    assert len(cases) == 120
    # Identical work and same execution model under each selected action.
    for row in cases:
        for plan in row["plans"].values():
            assert plan["borrowed_commands"] <= plan["limit"] <= row["size"]
            assert plan["restored_s"] <= plan["ready_s"]
        assert row["plans"]["keep"]["borrowed_commands"] == 0
    result = {
        "scope": "CPU counterfactual of the last verify-to-model edge. One serial slot per GPU.",
        "source": source.name, "source_input_sha256": input_hash,
        "source_run": "rollout-resource-policy-continuation-20261209-r2/dynarl_rollout",
        "source_physical_gpu": "8 H20, 1 training, 2 rollout, 1 forward, 4 dedicated tool initially",
        "fit_step": 1, "evaluation_step": 2,
        "fit_pairs": len(profiles[1]), "evaluation_pairs": len(profiles[2]),
        "benchmark_medians_s": {k: vars(v) for k, v in medians.items()},
        "handoff_s": startup, "restore_s": restore, "margin_s": MARGIN_S,
        "candidate_loan_limits": LOAN_LIMITS, "tool_slots": TOOL_SLOTS,
        "cpu_replay_gpu_commands": 0, "cpu_replay_policy_steps": 0,
        "comparison": {name: compare(cases, name) for name in cases[0]["plans"]
                       if name not in ("feedback", "guarded_feedback")},
        "oracle_gap_cases": sum(row["plans"]["feedback"]["ready_s"] - row["oracle_s"] > 1e-9 for row in cases),
        "cases": cases,
    }
    if guarded_feedback:
        result["guarded_feedback"] = {
            "reference": "transition_cost",
            "calibration_scenarios": "Cartesian product of P25/P50/P75 tool hold and reply service times.",
            "comparison": {name: compare(cases, name, treatment="guarded_feedback")
                           for name in ("transition_cost", "feedback", "keep")},
            "different_limits_from_point_estimate": sum(
                r["plans"]["guarded_feedback"]["limit"] != r["plans"]["feedback"]["limit"] for r in cases
            ),
            "retrospective_regression_diagnosis": explain_regressions(cases, profiles[2], medians, startup, restore),
        }
    output.write_text(json.dumps(result, indent=2) + "\n")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed two-step resource policy acceptance directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Output stem for the example figure.")
    parser.add_argument("--guarded-feedback", action="store_true", help="Also test a guarded loan against cost only.")
    args = parser.parse_args()
    cases = run(args.source, args.output, guarded_feedback=args.guarded_feedback)
    if args.figure:
        plot(cases, args.figure)
