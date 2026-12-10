"""Check actual tokenizer IDs against model dimensions before GPU initialization."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer
from science_env_bridge import TokenVocabulary


def check(model, output):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    vocabulary = TokenVocabulary(tokenizer)
    if vocabulary.ids[-1] >= config.vocab_size:
        raise ValueError("Tokenizer IDs exceed the model output dimension.")
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(config, name, None)
        if value is not None:
            vocabulary.validate(value if isinstance(value, list) else [value], name)
    result = dict(
        accepted=True, model=str(Path(model).resolve()), model_output_rows=config.vocab_size,
        tokenizer_ids=len(vocabulary.ids), maximum_token_id=vocabulary.ids[-1],
        unused_model_rows=config.vocab_size-len(vocabulary.ids),
        vocabulary_sha256=hashlib.sha256(json.dumps(vocabulary.ids).encode()).hexdigest(),
        tokenizer_class=type(tokenizer).__name__, sampling_mask="allowed_token_ids",
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.output)))
