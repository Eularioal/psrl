"""Trusted Science tools only. The container's PID 1 owns CPU imports, never a CUDA context."""

import json
import os
import re
import runpy
import select
import signal
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path

SOCKET = "/tmp/science-cpu.sock"
WORKER = "/study/partition_worker.py"


def validate(args, gpu):
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu):
        raise ValueError("Expected one GPU UUID")
    if len(args) != 10 or args[::2] != ["--mode", "--steps", "--learning-rate", "--data-root", "--checkpoint"]:
        raise ValueError("Unknown tool arguments")
    mode, epochs, rate, data, output = args[1::2]
    if mode not in ("train", "verify") or not 1 <= int(epochs) <= 1024 or float(rate) not in (0.0003, 0.001, 0.003):
        raise ValueError("Unknown Science action")
    bench = Path(data).parent.name
    if bench not in (
        "imageClassificationCifar10",
        "imageCaptioningCOCO",
        "languageModelingFineWeb",
        "naturalLanguageInferenceMNLI",
    ):
        raise ValueError("Unknown benchmark")
    subset = "public" if mode == "train" else "private"
    if data != f"/benchmark/{bench}/{subset}" or not re.fullmatch(r"/artifact/[a-f0-9]{32}/artifact/model.pt", output):
        raise ValueError("Task path mismatch")


def ensure_bert():
    # Import definitions only. Model state and the verifier artifact stay child-owned.
    import torch

    if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Unsafe parent before import")
    start = time.monotonic()
    from transformers import AutoTokenizer, BertForSequenceClassification  # noqa: F401

    if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Unsafe parent after import")
    return time.monotonic() - start


def execute(args, gpu, conn, listener):
    import torch

    validate(args, gpu)
    extra = 0.0
    if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Import parent must be a single CPU thread")
    with tempfile.TemporaryFile() as log:
        pid = os.fork()
        if not pid:
            try:
                conn.close()
                listener.close()
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu
                os.environ.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
                if torch.cuda._is_in_bad_fork():
                    raise RuntimeError("The import parent touched the CUDA runtime before fork")
                import hashlib

                def stamp(name):
                    return [name, hashlib.sha256(Path(name).read_bytes()).hexdigest()]

                stamp_record = dict(
                    cwd=os.getcwd(),
                    parent=os.getppid(),
                    pid=os.getpid(),
                    tf_source=TF_SOURCE,
                    tf_import_s=TF_S,
                    eager_s=EAGER_S,
                    lazy_s=extra,
                    mode=os.environ.get("PSRL_BERT_MODE"),
                    inherited="transformers.models.bert.modeling_bert" in sys.modules,
                    files=[stamp(name) for name in (__file__, WORKER, "/study/examples/mlgym_bench/nlp.py")],
                )
                print("BERT_RECEIPT=" + json.dumps(stamp_record), flush=True)
                sys.argv = [WORKER, *args]
                runpy.run_path(WORKER, run_name="__main__")
                actual = str(torch.cuda.get_device_properties(0).uuid)
                if (actual[4:] if actual.startswith("GPU-") else actual).lower() != gpu[4:].lower():
                    raise RuntimeError(f"Expected {gpu} got {actual}")
                print("CPU_CHILD=" + json.dumps(dict(pid=os.getpid(), gpu=gpu)), flush=True)
                sys.stderr.flush()
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)
        deadline = time.monotonic() + 245
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() > deadline or select.select([conn], [], [], 0.02)[0]:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                raise RuntimeError("Tool timeout or disconnected client")
        log.seek(0)
        return dict(status=status, log=log.read(256 * 1024).decode(errors="replace"))


def serve(language):
    global EAGER_S, TF_SOURCE, TF_S
    TF_SOURCE, TF_S = None, 0.0
    EAGER_S = 0.0
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.umask(0o077)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if os.getpid() != 1:
        raise RuntimeError("Expected container PID 1")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    start = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(SOCKET)
        listener.listen(1)
        import torch

        if language:
            local = os.environ.get("PSRL_LOCAL_TF") == "1"
            if local:
                sys.path.insert(0, "/opt/psrl-dependency")
            before = time.monotonic()
            import transformers

            TF_S = time.monotonic() - before
            TF_SOURCE = transformers.__file__
            if TF_SOURCE.startswith("/opt/psrl-dependency/") != local:
                raise RuntimeError("Unexpected Transformers import location")

            if os.environ.get("PSRL_BERT_MODE") == "eager":
                EAGER_S = ensure_bert()
        if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("Preload must leave a single CPU thread")
        elapsed = time.monotonic() - start
        shell = os.fork()
        if not shell:
            listener.close()
            os.umask(0o022)
            os.execv("/bin/bash", ["/bin/bash", "-l"])
        Path("/tmp/cpu-shell.pid").write_text(str(shell))
        listener.settimeout(1)
        while True:
            if os.waitpid(shell, os.WNOHANG)[0]:
                return
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(10)
                try:
                    with conn.makefile("rb") as stream:
                        incoming = json.loads(stream.readline(4096))
                    result = execute(incoming["args"], incoming["gpu"], conn, listener)
                except Exception:
                    result = dict(status=1, log=traceback.format_exc())
                try:
                    conn.sendall(json.dumps(dict(result, preload_s=elapsed)).encode())
                except OSError:
                    pass


def client(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    validate(args, gpu)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(275)
        conn.connect(SOCKET)
        conn.sendall(json.dumps(dict(gpu=gpu, args=args)).encode() + b"\n")
        with conn.makefile("rb") as stream:
            result = json.loads(stream.read(1024 * 1024))
    print(result["log"], flush=True)
    print("CPU_PRELOAD_S=" + str(result["preload_s"]), flush=True)
    if result["status"]:
        raise RuntimeError("Science child failed")


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(sys.argv[2] == "language")
    else:
        client(sys.argv[1:])
