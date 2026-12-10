"""Preserve token and version safeguards when author scheduling owns generation."""

import copy

from science_env_bridge import TokenVocabulary


async def generate_native(worker, ids, remaining):
    """Call the unchanged author generation method with validated Science inputs."""
    if not ids or type(remaining) is not int or remaining <= 0:
        raise ValueError("Native generation requires a prompt and positive token budget.")
    vocabulary = getattr(worker, "science_vocabulary", None)
    if vocabulary is None:
        vocabulary = worker.science_vocabulary = TokenVocabulary(worker._tokenizer)
    vocabulary.validate(ids, "input")
    params = vocabulary.constrain(copy.deepcopy(worker._sampling_params))
    available = worker._cfg.runner.seq_length - len(ids)
    if available <= 0:
        raise ValueError("The native Science prompt exhausted its context budget.")
    params.max_tokens = min(remaining, available)
    params.min_tokens = min(getattr(params, "min_tokens", 0), params.max_tokens)
    version = worker.science_native_version
    result = (await worker.generate(input_ids=ids, sampling_params=params))[0]
    if worker.science_native_version != version:
        raise RuntimeError("Native generation crossed a policy weight version.")
    if result is None:
        return [], False
    item = result.outputs[0]
    tokens = list(item.token_ids)
    vocabulary.validate(tokens, "output")
    return tokens, item.finish_reason not in (None, "abort")
