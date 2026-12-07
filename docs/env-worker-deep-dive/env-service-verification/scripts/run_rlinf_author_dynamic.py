"""Run a bounded single-node probe of the published RLinf dynamic scheduler."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import yaml

COMMIT = "0488c53be432f76233f83d6429bd4bd65a732138"
AUTHOR_CONFIG = "tests/e2e_tests/dynamic_scheduler/qwen2.5-1.5b-grpo-dynamic-mg-vllm.yaml"
LOCK = "/tmp/psrl-vision-startup-optimized-20261130.lock"


def command(*argv, timeout=12, **kwargs):
    return subprocess.check_output(argv, text=True, timeout=timeout, **kwargs)


def sample():
    query = "index,uuid,memory.used,utilization.gpu"
    gpu_text = command("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")
    process_text = command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
    rows = [line.split(",") for line in gpu_text.strip().splitlines()]
    devices = {int(index): [uid.strip(), int(used), int(util)] for index, uid, used, util in rows}
    if len(devices) != 8:
        raise RuntimeError(f"Expected eight physical GPUs, observed {len(devices)!r}.")
    return {"devices": devices, "processes": process_text.splitlines()}


def idle(record):
    return not record["processes"] and all(used < 64 and util == 0 for _, used, util in record["devices"].values())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args):
    if (args.model / "model.safetensors").stat().st_size < 3_000_000_000:
        raise ValueError("The model weights are incomplete.")
    args.output.mkdir(exist_ok=False)
    frozen = args.output / "author"
    frozen.mkdir()
    archive = args.output / "author.tar"
    subprocess.run(
        ["git", "-C", str(args.author), "archive", "-o", str(archive), COMMIT],
        check=True,
        timeout=60,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(frozen)], check=True, timeout=60)
    for patch in args.patch:
        subprocess.run(["patch", "-p1", "--batch", "--forward", "-i", str(patch)], cwd=frozen, check=True, timeout=30)
    cfg = yaml.safe_load((frozen / AUTHOR_CONFIG).read_text())
    cfg["runner"].update(max_steps=2, max_epochs=1, val_check_interval=-1, seq_length=256, output_dir=str(args.output))
    cfg["algorithm"]["sampling_params"]["max_new_tokens"] = 96
    cfg["algorithm"]["group_size"] = 2
    cfg["data"].update(
        train_data_paths=[str(args.data)],
        val_data_paths=None,
        max_prompt_length=128,
        num_workers=0,
    )
    cfg["actor"]["model"]["megatron_checkpoint"] = None
    cfg["actor"]["tokenizer"]["tokenizer_model"] = str(args.model)
    cfg["actor"]["megatron"].update(use_hf_ckpt=True, distributed_timeout_minutes=4)
    cfg["actor"]["megatron"]["ckpt_convertor"]["process_num"] = 2
    cfg["rollout"]["gpu_memory_utilization"] = 0.24
    cfg["rollout"]["model"]["model_path"] = str(args.model)
    cfg["rollout"]["vllm"].update(enable_flash_infer_sampler=False, max_num_batched_tokens=512)
    (args.output / "probe.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "author_commit": COMMIT,
                "author_archive_sha256": digest(archive),
                "patches": {p.name: digest(p) for p in args.patch},
                "patched_sources": {
                    name: digest(frozen / name)
                    for name in (
                        "examples/reasoning/main_grpo.py",
                        "rlinf/scheduler/hardware/accelerators/nvidia_gpu.py",
                    )
                },
                "model_files": {p.name: digest(p) for p in sorted(args.model.iterdir()) if p.is_file()},
                "dataset_sha256": digest(args.data),
                "protocol": "Two-step arithmetic mechanism probe using the published model family and placement.",
            },
            indent=2,
        )
        + "\n"
    )


def launch(args):
    import ray

    initial = sample()
    if not idle(initial):
        raise RuntimeError("The node has active GPU work or unavailable GPU capacity.")
    ray_dir = "/tmp/rd-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = ray_dir
    process = None
    try:
        context = ray.init(
            address="local",
            _node_ip_address=args.node,
            _temp_dir=ray_dir,
            num_gpus=4,
            num_cpus=32,
            include_dashboard=False,
        )
        nodes = [node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]]
        if nodes != [args.node]:
            raise RuntimeError(f"Unexpected Ray nodes {nodes!r}.")
        os.environ["RAY_ADDRESS"] = context.address_info["gcs_address"]
        print("RAY_IDENTITY", args.node, os.environ["RAY_ADDRESS"], ray_dir, flush=True)
        code = args.output / "author/examples/reasoning/main_grpo.py"
        with (args.output / "driver.log").open("w") as log:
            process = subprocess.Popen(
                [
                    "timeout",
                    "-k",
                    "15",
                    str(args.timeout),
                    sys.executable,
                    "-u",
                    str(code),
                    "--config-path",
                    str(args.output),
                    "--config-name",
                    "probe",
                ],
                cwd=args.output,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with (args.output / "gpu.jsonl").open("w") as timeline:
                while process.poll() is None:
                    try:
                        record = sample()
                    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
                        record = {"error": repr(error)}
                    timeline.write(json.dumps({"at": time.time(), **record}) + "\n")
                    timeline.flush()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
        return process.returncode
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        ray.shutdown()
        for _ in range(15):
            try:
                final = sample()
                final["idle"] = idle(final)
                if final["idle"]:
                    break
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
                final = {"idle": False, "error": repr(error)}
            time.sleep(1)
        (args.output / "gpu-release.json").write_text(json.dumps(final, indent=2) + "\n")


def stop(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--author", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--patch", type=Path, action="append", default=[])
    parser.add_argument("--node")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.node is None:
        if not all((args.author, args.model, args.data)):
            parser.error("Preparation requires author, model, and data paths.")
        prepare(args)
        return 0
    with Path(LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, stop)
        try:
            status = launch(args)
        except KeyboardInterrupt:
            status = 130
        except Exception:
            (args.output / "exit").write_text("1\n")
            raise
        (args.output / "exit").write_text(f"{status}\n")
        return status


if __name__ == "__main__":
    sys.exit(main())
