"""Run bounded MLGym language tasks with independent hidden-data GPU evaluation."""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path


def evaluate(mode, data, checkpoint, private, *, task, model_root, upstream_path,
             epochs=1, learning_rate=0.001, phase_hook=None):
    """Train or score a fixed language architecture with explicit input and artifact paths."""
    phase = phase_hook or (lambda name: None)
    phase("dependency_import")
    import torch
    from safetensors.torch import load_file, save_file

    if not torch.cuda.is_available():
        raise RuntimeError("Language tasks require CUDA.")
    torch.manual_seed(42)
    training = mode == "train"
    if task not in ("languageModelingFineWeb", "naturalLanguageInferenceMNLI"):
        raise ValueError(f"Unsupported language task {task!r}.")
    if epochs < 1 or learning_rate <= 0:
        raise ValueError("Epoch count and learning rate must be positive.")
    phase("data_read")
    data = Path(data if training else private)
    rows = json.loads((data / "rows.json").read_text())
    checkpoint = Path(checkpoint)
    phase("model_setup")
    if task == "languageModelingFineWeb":
        spec = importlib.util.spec_from_file_location("trusted_fineweb", str(upstream_path))
        upstream = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = upstream
        spec.loader.exec_module(upstream)
        model = upstream.Model(upstream.ModelConfig(vocab_size=256, n_layer=2, n_head=2, n_embd=64)).cuda()
        selected = dict(model.named_parameters())
    else:
        phase("bert_classes")
        from transformers import AutoTokenizer, BertForSequenceClassification

        phase("bert_tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(model_root, local_files_only=True)
        phase("bert_cpu_model")
        model = BertForSequenceClassification.from_pretrained(
            model_root, num_labels=3, local_files_only=True, attn_implementation="eager"
        )
        phase("bert_to_gpu")
        model = model.cuda()
        phase("bert_select")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        selected = {k: v for k, v in model.named_parameters() if k.startswith("classifier.")}
        for parameter in selected.values():
            parameter.requires_grad_(True)
    model.eval()
    if not training:
        phase("restore_head")
        state = load_file(str(checkpoint), device="cuda")
        if set(state) != set(selected):
            raise ValueError("Checkpoint keys do not match the fixed architecture.")
        for name, value in state.items():
            if value.shape != selected[name].shape or not torch.isfinite(value).all():
                raise ValueError("Checkpoint contains invalid weights.")
            selected[name].data.copy_(value)
    phase(f"{mode}_prepare")
    optimizer = torch.optim.AdamW(selected.values(), lr=learning_rate) if training else None
    losses, correct = [], 0
    phase(f"{mode}_compute")
    for row in rows[:2] * epochs if training else rows:
        with torch.set_grad_enabled(training):
            if task == "languageModelingFineWeb":
                tokens = list(row["text"].encode("utf-8"))[:129]
                if len(tokens) < 3:
                    raise ValueError("Language sample is too short.")
                x = torch.tensor([tokens[:-1]], device="cuda")
                y = torch.tensor([tokens[1:]], device="cuda")
                _, loss = model(x, y)
            else:
                inputs = tokenizer(row["text1"], row["text2"], return_tensors="pt", truncation=True, max_length=128)
                inputs = {k: v.cuda() for k, v in inputs.items()}
                result = model(**inputs, labels=torch.tensor([row["label"]], device="cuda"))
                loss = result.loss
                correct += int(result.logits.argmax(-1).item() == row["label"])
        if not torch.isfinite(loss):
            raise ValueError("Loss must be finite.")
        losses.append(float(loss.detach()))
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    phase("checkpoint_save" if training else "score_reporting")
    if training:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in selected.items()}, str(checkpoint))
    torch.cuda.synchronize()
    mean = sum(losses) / len(losses)
    return {
        "reward": math.exp(-mean) if task == "languageModelingFineWeb" else correct / len(losses),
        "loss": mean,
        "cuda": 1,
        "local_evaluation": 1,
        "eval_valid": 1,
        "examples": len(losses),
        "optimizer_updates": len(losses) if training else 0,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "metric_name": "exp_negative_loss" if task == "languageModelingFineWeb" else "accuracy",
    }


def execute(mode, task):
    return evaluate(mode, Path("/data/public"), Path("/logs/artifacts/model.safetensors"),
                    Path("/data/private"), task=task, model_root=Path("/model"),
                    upstream_path=Path("/opt/task/upstream.py"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    parser.add_argument("--task", required=True, choices=("languageModelingFineWeb", "naturalLanguageInferenceMNLI"))
    args = parser.parse_args()
    result = execute(args.mode, args.task)
    if args.mode == "verify":
        Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
        Path("/logs/verifier/reward.json").write_text(json.dumps(result))
    print(json.dumps(result))
