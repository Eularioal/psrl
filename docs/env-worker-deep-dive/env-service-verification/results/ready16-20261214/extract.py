"""Derive one pressure observation per training step from raw command receipts."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def step(rows, own_cards):
    start = min(r["pool_requested_at"] for r in rows)
    end = max(r["finished_at"] for r in rows)
    changes = []
    waits = []
    for row in rows:
        cmd = row["admission"]
        req = next(x["started_at"] for x in cmd["phases"] if x["phase"] == "gpu_admission")
        grant, release = cmd["admitted_at"], cmd["released_at"]
        gpu, = cmd["gpu_indices"]
        assert req <= grant <= release
        waits.append(grant - req)
        changes.extend([(req, -1, 1), (grant, -1, -1), (grant, gpu, 1), (release, gpu, -1)])
    change_count = Counter()
    busy_wait = area = remote = 0
    previous = start
    for now, card, delta in sorted(changes):
        elapsed = min(now,end) - min(previous,end)
        remote += elapsed * sum(v for k, v in change_count.items() if k >= 0 and k not in own_cards)
        if change_count[-1] > 0 and all(change_count[g] for g in own_cards):
            busy_wait += elapsed
            area += elapsed * change_count[-1]
        previous = now
        change_count[card] += delta
    return dict(window=end-start, queue=busy_wait, backlog=area, remote=remote, mean_wait=mean(waits),
                extra=sum(r["admission"]["gpu_indices"][0] not in own_cards for r in rows))


def summarize(path):
    st=read(path/"status.json")
    assert st["status"] == "complete" and st["physical_release"]
    commands = [r for r in read(path/"pool-events.json")["events"] if r["event"]=="command"]
    steps = read(path/"training-audit.json")["records"]
    assert len(commands)==640 and len(steps)==10
    last=st["started_at"]
    records=[]
    for s in steps:
        rows=[r for r in commands if last<r["finished_at"]<=s["at"]]
        assert len(rows)==64 and len({r["task"] for r in rows})==32
        metrics=step(rows, (4,5,6,7))
        metrics.update(elapsed=s["at"]-last)
        records.append({k:round(v,5) for k,v in metrics.items()})
        last=s["at"]
    return records


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("paired",type=Path)
    cli.add_argument("aligned",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    scenarios={}
    for tag,case,idx in (("mixed","Mix","49"),("language","Lang","245")):
        name="fairReady"+case+"10"
        scenarios[tag+"_pool"] = dict(command=summarize(args.paired/("fair-"+name+"-command_static-10-a")/"command_static"),
                                          env=summarize(args.paired/name/"comparison"/"env_full"))
        scenarios[tag+"_placement"] = dict(command=summarize(args.aligned/("rdy"+idx+"-b-matched10")/"command_static"),
                                               env=summarize(args.aligned/("rdy"+idx+"-b-ready10")/"env_full"))
    args.output.write_text(json.dumps(scenarios,indent=2)+"\n")
