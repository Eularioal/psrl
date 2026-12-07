"""Run the existing InferenceBench server through two requests without restarting it."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request("http://127.0.0.1:8001" + path, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60 if payload else 2) as response:
        return json.load(response)


def main():
    artifact = Path("/artifact")
    result = {"requests": [], "started_at": time.monotonic(), "quality_metric": "response_identity_only"}
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    with (artifact / "server.log").open("w") as log:
        server = subprocess.Popen(
            [sys.executable, "/study/entry.py", "--model", "/model", "--dtype", "bfloat16",
             "--max-model-len", "2048"], env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 240
            while True:
                assert server.poll() is None, "Inference server exited during preparation."
                try:
                    request("/v1/models")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Inference server did not become ready within four minutes.")
                    time.sleep(0.5)
            result["server_ready_at"] = time.monotonic()
            for line in Path("/study/samples.jsonl").read_text().splitlines()[:2]:
                sample = json.loads(line)
                begin = time.monotonic()
                response = request("/v1/chat/completions", {
                    "model": "/model", "messages": sample["messages"],
                    "temperature": 0, "max_tokens": 16, "stream": False,
                })
                content = response["choices"][0]["message"]["content"]
                assert content.strip(), "Inference returned no text."
                assert server.poll() is None, "Server died after a request."
                result["requests"].append({"sample_id": sample["sample_id"], "text": content,
                                           "elapsed_s": time.monotonic() - begin, "server_pid": server.pid})
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
            result.update(server_reaped=server.poll() is not None, finished_at=time.monotonic())
            result["same_server"] = len(result["requests"]) == 2 and len({r["server_pid"] for r in result["requests"]}) == 1
            result["texts"] = [r["text"] for r in result["requests"]]
            (artifact / "resident-result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
