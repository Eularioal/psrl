"""Separate completed-batch supply waits from policy computation in saved PSRL runs."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


def audit(root):
    rows = {}
    for name, mode in [
        ("episode_static", "fixed"),
        ("command_static", "fixed"),
        ("command_elastic", "resident"),
        ("rlinf_native_tools", "fixed"),
    ]:
        arm = root / name / mode
        console = (arm / "trainer-console.log").read_text()
        steps = {}
        for line in console.splitlines():
            match = re.search(r"\bstep:(\d+) - ", line)
            if match:
                steps[int(match[1])] = {k: float(v) for k, v in re.findall(r"(timing_s/[\w_]+):([\d.e+-]+)", line)}
        logs = arm / "psrl_logs"
        waiting, ready, instant = {}, {}, []
        for path in logs.rglob("AgentLoopManager.log"):
            for line in path.read_text().splitlines():
                match = re.search(
                    r"(Waiting for training buffer|Adding ready buffer|Training buffer ready): buffer_id=(\d+)", line
                )
                if not match:
                    continue
                stamp = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").timestamp()
                kind, key = match[1], int(match[2])
                if kind.startswith("Waiting"):
                    waiting[key] = stamp
                elif kind.startswith("Adding"):
                    ready[key] = stamp
                else:
                    instant.append(key)
        totals = {
            key: sum(row.get(key, 0) for row in steps.values())
            for key in ("timing_s/step", "timing_s/wait_for_gen", "timing_s/update_actor", "timing_s/old_log_prob")
        }
        waits = {str(key): ready[key] - stamp for key, stamp in waiting.items() if key in ready}
        rows[name] = {
            "steps": len(steps),
            "timing_totals": totals,
            "observed_supply_wait_s": waits,
            "already_ready_buffer_ids": instant,
            "step_timings": steps,
            "backend": "fsdp2",
            "colocate_validate_and_train": False,
        }
    return {
        "source": str(root),
        "scope": "Saved ten-step real PSRL logs. This is an audit, not a new training run.",
        "arms": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result["arms"].items():
        print(
            name,
            row["timing_totals"],
            "supply_waits",
            len(row["observed_supply_wait_s"]),
            "sum",
            round(sum(row["observed_supply_wait_s"].values()), 3),
            "ready",
            row["already_ready_buffer_ids"],
        )
