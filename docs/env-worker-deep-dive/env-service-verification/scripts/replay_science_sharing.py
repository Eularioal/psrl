"""Offline sensitivity study of pressure feedback using matched Science step traces."""

import argparse
import json
from pathlib import Path


def should_share(sample, *, credit, threshold):
    """Count both jobs still waiting and those already served outside the dedicated pool."""
    if sample["window"] <= 0 or min(sample["backlog"], sample["remote"], credit, threshold) < 0:
        raise ValueError("Check interval, demand and threshold.")
    return sample["backlog"] + credit * sample["remote"] >= threshold * sample["window"]


def replay(pair, *, threshold=1.0, credit=1.0):
    """Choose each step from previous observations only. Counterfactual timings are proxies."""
    if len(pair["command"]) != len(pair["env"]) or not pair["command"]:
        raise ValueError("Expected a nonempty pair of equal length.")
    mode = "command"
    decisions = []
    windows = 0.0
    for index in range(len(pair["command"])):
        sample = pair[mode][index]
        decisions.append(mode)
        windows += sample["window"]
        mode = "env" if should_share(sample, credit=credit, threshold=threshold) else "command"
    return {
        "share_steps": [i + 1 for i, choice in enumerate(decisions) if choice == "env"],
        "switches": sum(x != y for x, y in zip(decisions, decisions[1:])),
        "spliced_tool_seconds": round(windows, 2),
    }


def study(data):
    output = {}
    for name, pair in data.items():
        command = pair["command"]
        seconds = sum(row["window"] for row in command)
        output[name] = {
            "all_busy_wait_fraction": round(sum(row["queue"] for row in command) / seconds, 4),
            "mean_waiting_when_counting_only_busy_intervals": round(
                sum(row["backlog"] for row in command) / seconds, 3
            ),
            "tool_seconds": {key: round(sum(r["window"] for r in rows), 2) for key, rows in pair.items()},
            "sensitivity": {
                str(t): {str(c): replay(pair, credit=c, threshold=t) for c in (0, 0.5, 1)}
                for t in (0.5, 1, 2)
            },
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(study(json.loads(parser.parse_args().source.read_text())), indent=2))
