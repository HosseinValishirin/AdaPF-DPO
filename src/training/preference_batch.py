"""Response-only targets for causal preference training."""


def build_dpo_batch_features(
    batch, tokenizer, max_prompt_length, max_length, device, *,
    padding_side=None, include_example_ids=False,
):
    """Encode both alternatives using the same prompt and padded coordinate system."""
    if not batch:
        raise ValueError("A preference batch must contain at least one pair")
    if max_prompt_length < 1 or max_length < 2:
        raise ValueError("A causal pair needs room for a prompt token and EOS")
    if tokenizer.eos_token_id is None:
        raise ValueError("Preference training requires an EOS token")
    side = tokenizer.padding_side if padding_side is None else padding_side
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported padding side: {side}")

    prompts = [f"<|user|>\n{ex['prompt']}\n<|assistant|>\n" for ex in batch]
    prefix_limit = min(max_prompt_length, max_length - 1)
    prefixes = [
        tokenizer(text, add_special_tokens=False, truncation=True,
                  max_length=prefix_limit)["input_ids"]
        for text in prompts
    ]
    if any(not prefix for prefix in prefixes):
        raise ValueError("Each response must have a preceding prompt token")

    sequences = []
    for field in ("chosen", "rejected"):
        for example, prefix in zip(batch, prefixes):
            available = max_length - len(prefix) - 1
            response = []
            if available:
                response = tokenizer(
                    example[field], add_special_tokens=False, truncation=True,
                    max_length=available,
                )["input_ids"]
            sequences.append(prefix + response + [tokenizer.eos_token_id])

    # A common width keeps the later concatenated loss batch on the same padding side.
    encoded = tokenizer.pad(
        {"input_ids": sequences}, padding=True, padding_side=side,
        return_attention_mask=True, return_tensors="pt",
    )
    ids = encoded["input_ids"]
    attention = encoded["attention_mask"]
    prefix_lengths = ids.new_tensor([len(prefix) for prefix in prefixes] * 2).unsqueeze(1)
    # Count attended tokens from one. EOS remains a target even when pad_id == eos_id.
    target = attention.bool() & (attention.cumsum(dim=1) > prefix_lengths)
    encoded["labels"] = ids.masked_fill(~target, -100)
    tensors = {key: value.to(device) for key, value in encoded.items()}
    n = len(batch)
    features = {
        "chosen": {key: value[:n] for key, value in tensors.items()},
        "rejected": {key: value[n:] for key, value in tensors.items()},
        "prompts": prompts,
    }
    if include_example_ids:
        features["example_ids"] = [int(ex.get("example_id", i)) for i, ex in enumerate(batch)]
    return features
