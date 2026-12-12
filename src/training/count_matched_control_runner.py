"""Preference training with response-only targets."""
import os
import sys
import gc
import json
import csv
import random
import argparse
from dataclasses import dataclass, asdict
import shutil
from typing import Dict, Optional, List, Tuple
import logging
import time
import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .preference_batch import build_dpo_batch_features
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    set_seed as hf_set_seed,
)
from datasets import load_dataset, Dataset, DatasetDict
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTConfig, SFTTrainer   
from .policy_checkpoint import (
    base_identity, check_destination, load_full_model, load_policy, load_sft_backbone,
    policy_manifest, record_sft, save_policy, verify_sft_tokenizer,
)
from .policy_generation import write_responses
from .distributed_preference import (
    init_distributed, keep_all, logical_shards, make_preference_dataloader, prepare_shard,
    rank, require_single_process, retained_update, shared_indices, synchronize_replicas,
    validate_batch_config, world_size as get_world_size,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import math
import torch.distributed as dist


def is_main_process():
    return rank() == 0


def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


# =========================
# Config
# =========================

@dataclass
class RunConfig:
    dataset_name: str
    output_dir: str
    dataset_path: Optional[str] = None

    base_model: str = "meta-llama/Meta-Llama-3-8B"
    seed: int = 42

    # Held-out fraction for UltraFeedback, which has no test split.
    ultrafeedback_test_ratio: float = 0.10

    # Maximum sequence and generation lengths.
    max_length: int = 512
    max_prompt_length: int = 256
    max_new_tokens: int = 256

    sft_epochs: float = 1.0
    sft_lr: float = 1e-5
    sft_batch_size: int = 96
    sft_grad_accum: int = 1 
    sft_weight_decay: float = 0.0 

    dpo_epochs: float = 1.0 
    dpo_lr: float = 5e-5
    dpo_beta: float = 0.1 
    dpo_batch_size: int = 32
    dpo_grad_accum: int = 1
    optimizer_profile: str = "adamw_warmup"
    dpo_weight_decay: Optional[float] = None

    sft_lora_rank: int = 0
    dpo_lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 100

    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    save_total_limit: int = 2
    logging_steps: int = 10

    # Optional data-size caps for quick test runs.
    train_size: Optional[int] = None
    test_size: Optional[int] = None

    adapt_alpha: float = 0.5
    adapt_ema_beta: float = 0.9
    adapt_tau: float = 1.0
    adapt_eps_hat_init: float = 0.5

    pref_mode: str = "adapt"   # one of: adapt, vanilla, fixedq, rappo, count_matched_static
    fixed_q: int = 4
    count_match_schedule_path: Optional[str] = None
    mechanism_log_path: Optional[str] = None

    # evaluation
    eval_avg_reward: bool = True

    reward_model_name: str = "LxzGordon/URM-LLaMa-3.1-8B"
    reward_batch_size: int = 8
    reward_max_length: int = 1024

    candidate_name: Optional[str] = None

    # housekeeping
    save_generations_csv: bool = True
    delete_dpo_ckpt_after_eval: bool = False

    # reuse shared SFT ckpt across modes; if set+exists, skip SFT
    pretrained_sft_dir: Optional[str] = None
    # if True: only run SFT then exit
    sft_only: bool = False
    # if True: skip DPO training, only run generation+eval on existing dpo_ckpt
    eval_only: bool = False
    sft_base_unverified: bool = False
    # if True: skip generation+eval after DPO training
    skip_eval: bool = False
    # if True: load the SFT checkpoint and run a tiny generation-only sanity check
    generation_sanity_check: bool = False
    generation_sanity_n: int = 20
    # Must be None; DeepSpeed configurations are rejected.
    deepspeed_config: Optional[str] = None
    preference_padding_side: str = "left"


# =========================
# Utils
# =========================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def has_model_checkpoint(path: Optional[str]) -> bool:
    if not path or not os.path.isdir(path):
        return False

    config_path = os.path.join(path, "config.json")
    has_config = os.path.isfile(config_path) or os.path.isfile(os.path.join(path, "adapter_config.json"))
    if not has_config:
        return False

    model_files = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
    )
    return any(os.path.isfile(os.path.join(path, name)) for name in model_files)

def save_json(obj: Dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def clean_text(x) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = str(x)
    return x.strip()

# Generated text can leak dataset/chat-template scaffolding. Keep these
# patterns line anchored where possible so ordinary words like "user" inside a
# real answer are preserved, while fake turns and evaluator templates are cut.
SPECIAL_TEMPLATE_TOKEN_RE = re.compile(r"(?i)<\|[^>\n\r]{1,80}\|>|<extra_id_\d+>")
ROLE_MARKER_RE = re.compile(
    r"(?im)(^|\n)\s*(?:[*_#>`\-\s]*)"
    r"(?:User|Assistant|Human|Bot|System|Prompt|Response|Evaluation|"
    r"User prompt|Assistant response|Assistant evaluator)"
    r"(?:[*_#>`\-\s]*)\s*:"
)
EXTRA_ID_ROLE_MARKER_RE = re.compile(
    r"(?i)<extra_id_\d+>\s*(?:User|Assistant|Human|Bot|System|Prompt|Response|Evaluation)\b"
)
PROMPT_ROLE_MARKER_RE = re.compile(
    r"(?im)<\|[^>\n\r]{1,80}\|>|<extra_id_\d+>\s*"
    r"(?:User|Assistant|Human|Bot|System|Prompt|Response|Evaluation)\b|"
    r"(^|\n)\s*(?:[*_#>`\-\s]*)"
    r"(?:User|Assistant|Human|Bot|System|Prompt|Response|Evaluation|"
    r"User prompt|Assistant response|Assistant evaluator)"
    r"(?:[*_#>`\-\s]*)\s*:"
)
SPECIAL_ROLE_MARKERS = [
    "<|user|>",
    "<|assistant|>",
    "<|endassistant|>",
    "<|prompt|>",
    "<|assistant_evaluator|>",
]


def first_generated_role_marker(text: str) -> Tuple[Optional[int], Optional[str]]:
    if text is None:
        return None, None
    hits: List[Tuple[int, str]] = []
    for marker in SPECIAL_ROLE_MARKERS:
        pos = text.find(marker)
        if pos >= 0:
            hits.append((pos, marker))
    special_match = SPECIAL_TEMPLATE_TOKEN_RE.search(text)
    if special_match:
        hits.append((special_match.start(), special_match.group(0).strip()))
    match = ROLE_MARKER_RE.search(text)
    if match:
        hits.append((match.start(), match.group(0).strip()))
    extra_match = EXTRA_ID_ROLE_MARKER_RE.search(text)
    if extra_match:
        hits.append((extra_match.start(), extra_match.group(0).strip()))
    if not hits:
        return None, None
    return min(hits, key=lambda item: item[0])


def clean_generated_response(text) -> str:
    """Trim generated text at role/fake-dialogue markers before evaluation."""
    text = clean_text(text)
    # Some models begin with a wrapper label such as "**User prompt:**" before
    # emitting answer content. Strip only that leading wrapper; markers that
    # appear later are treated as fake-turn continuations and are cut.
    for _ in range(4):
        match = ROLE_MARKER_RE.match(text)
        if not match:
            break
        text = text[match.end():].lstrip()
    for _ in range(4):
        match = SPECIAL_TEMPLATE_TOKEN_RE.match(text)
        if not match:
            break
        text = text[match.end():].lstrip()
    if text.startswith(">"):
        lines = text.splitlines()
        idx = 0
        while idx < len(lines) and (lines[idx].lstrip().startswith(">") or not lines[idx].strip()):
            idx += 1
            if idx > 0 and idx < len(lines) and lines[idx - 1].strip() == "" and lines[idx].strip():
                break
        text = "\n".join(lines[idx:]).lstrip()
    pos, _marker = first_generated_role_marker(text)
    if pos is not None:
        text = text[:pos]
    return text.strip()


def clean_prompt_for_generation(prompt) -> Tuple[str, bool]:
    """Remove embedded fake assistant/user turns from prompts before generation.

    If the dataset prompt contains a fake multi-turn transcript, prefer the
    original user request before embedded assistant turns. This avoids feeding
    generated assistant text back as part of the prompt.
    """
    original = clean_text(prompt)
    matches = list(PROMPT_ROLE_MARKER_RE.finditer(original))
    if not matches:
        return original, False

    def marker_role(marker: str) -> str:
        marker_lower = marker.lower()
        if "<|user|>" in marker_lower or "user" in marker_lower or "human" in marker_lower:
            return "user"
        if "<|assistant|>" in marker_lower or "<|endassistant|>" in marker_lower or "assistant" in marker_lower or "bot" in marker_lower:
            return "assistant"
        if "system" in marker_lower:
            return "system"
        return "other"

    leading = original[:matches[0].start()].strip()
    if leading:
        return leading, leading != original

    user_segments: List[str] = []
    for idx, match in enumerate(matches):
        role = marker_role(match.group(0))
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(original)
        segment = original[match.end():next_start].strip()
        if role == "user" and segment:
            user_segments.append(segment)

    if user_segments:
        cleaned = user_segments[-1].strip()
    else:
        cleaned = original[:matches[0].start()].strip()
    return cleaned, cleaned != original


def contains_generation_artifact(text: str) -> bool:
    if not text:
        return False
    if SPECIAL_TEMPLATE_TOKEN_RE.search(text):
        return True
    return ROLE_MARKER_RE.search(text) is not None or EXTRA_ID_ROLE_MARKER_RE.search(text) is not None


def contains_fake_multiturn(text: str) -> bool:
    if not text:
        return False
    marker_hits = len(SPECIAL_TEMPLATE_TOKEN_RE.findall(text))
    role_hits = len(ROLE_MARKER_RE.findall(text)) + len(EXTRA_ID_ROLE_MARKER_RE.findall(text))
    return (marker_hits + role_hits) > 0


def generation_eos_token_ids(tokenizer) -> List[int]:
    eos_ids = []
    for token_id in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]:
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            eos_ids.append(token_id)
    return eos_ids or [tokenizer.eos_token_id]


def generation_bad_words_ids(tokenizer) -> List[List[int]]:
    bad_strings = [
        "<|user|>",
        "<|assistant|>",
        "<|endassistant|>",
        "User:",
        "\nUser:",
        "Assistant:",
        "\nAssistant:",
        "Human:",
        "\nHuman:",
        "Bot:",
        "\nBot:",
        "System:",
        "\nSystem:",
        "Prompt:",
        "\nPrompt:",
        "Response:",
        "\nResponse:",
        "Evaluation:",
        "\nEvaluation:",
        "<|prompt|>",
        "<|assistant_evaluator|>",
        "**User:**",
        "**Assistant:**",
        "**User prompt:**",
        "**Assistant response:**",
        "*User:*",
        "*Assistant:*",
    ]
    for i in range(100):
        bad_strings.extend([
            f"<extra_id_{i}>",
            f"<extra_id_{i}>User",
            f"<extra_id_{i}>Assistant",
            f"<extra_id_{i}>Human",
            f"<extra_id_{i}>Bot",
            f"<extra_id_{i}>System",
        ])
    bad_ids: List[List[int]] = []
    seen = set()
    for text in bad_strings:
        ids = tokenizer.encode(text, add_special_tokens=False)
        key = tuple(ids)
        if ids and key not in seen:
            bad_ids.append(ids)
            seen.add(key)
    return bad_ids


def generation_artifact_stats(rows: List[Dict], max_new_tokens: int) -> Dict:
    n = len(rows)
    raw_lengths = [len(clean_text(r.get("raw_generated", r.get("generated", "")))) for r in rows]
    cleaned_lengths = [len(clean_text(r.get("generated", ""))) for r in rows]
    generated_tokens = [int(r.get("generated_new_tokens", 0)) for r in rows]
    marker_in_raw = sum(contains_generation_artifact(clean_text(r.get("raw_generated", ""))) for r in rows)
    fake_in_raw = sum(contains_fake_multiturn(clean_text(r.get("raw_generated", ""))) for r in rows)
    marker_after_clean = sum(contains_generation_artifact(clean_text(r.get("generated", ""))) for r in rows)
    fake_after_clean = sum(contains_fake_multiturn(clean_text(r.get("generated", ""))) for r in rows)
    empty_after_clean = sum(clean_text(r.get("generated", "")) == "" for r in rows)
    changed = sum(clean_text(r.get("raw_generated", "")) != clean_text(r.get("generated", "")) for r in rows)
    prompt_changed = sum(bool(r.get("generation_prompt_changed", False)) for r in rows)
    near_cap = sum(t >= int(max_new_tokens * 0.95) for t in generated_tokens)
    hit_cap = sum(t >= max_new_tokens for t in generated_tokens)
    stop_reasons: Dict[str, int] = {}
    for r in rows:
        reason = clean_text(r.get("generation_stop_reason", "unknown")) or "unknown"
        stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
    passed = (
        empty_after_clean == 0
        and marker_after_clean == 0
        and fake_after_clean == 0
        and marker_in_raw == 0
        and fake_in_raw == 0
        and changed == 0
        and near_cap < max(1, n // 4)
    )
    return {
        "n": n,
        "generation_prompt_changed": prompt_changed,
        "generation_prompt_changed_rate": prompt_changed / n if n else 0.0,
        "changed_after_cleaning": changed,
        "changed_after_cleaning_rate": changed / n if n else 0.0,
        "role_marker_in_raw": marker_in_raw,
        "role_marker_in_raw_rate": marker_in_raw / n if n else 0.0,
        "fake_multiturn_in_raw": fake_in_raw,
        "fake_multiturn_in_raw_rate": fake_in_raw / n if n else 0.0,
        "role_marker_after_cleaning": marker_after_clean,
        "role_marker_after_cleaning_rate": marker_after_clean / n if n else 0.0,
        "fake_multiturn_after_cleaning": fake_after_clean,
        "fake_multiturn_after_cleaning_rate": fake_after_clean / n if n else 0.0,
        "avg_raw_chars": float(np.mean(raw_lengths)) if raw_lengths else 0.0,
        "avg_cleaned_chars": float(np.mean(cleaned_lengths)) if cleaned_lengths else 0.0,
        "avg_generated_new_tokens": float(np.mean(generated_tokens)) if generated_tokens else 0.0,
        "median_generated_new_tokens": float(np.median(generated_tokens)) if generated_tokens else 0.0,
        "min_generated_new_tokens": int(min(generated_tokens)) if generated_tokens else 0,
        "max_generated_new_tokens": int(max(generated_tokens)) if generated_tokens else 0,
        "empty_cleaned_outputs": empty_after_clean,
        "empty_cleaned_outputs_rate": empty_after_clean / n if n else 0.0,
        "near_max_new_tokens": near_cap,
        "near_max_new_tokens_rate": near_cap / n if n else 0.0,
        "hit_max_new_tokens": hit_cap,
        "hit_max_new_tokens_rate": hit_cap / n if n else 0.0,
        "max_new_tokens": max_new_tokens,
        "generation_stop_reasons": stop_reasons,
        "sanity_pass": passed,
    }


def should_stop_generation_text(
    text: str,
    token_count: int,
    max_new_tokens: int,
    enable_sentence_boundary: bool = True,
    sentence_boundary_min_tokens: int = 60,
) -> bool:
    text = clean_text(text)
    if token_count >= max_new_tokens:
        return True
    if not enable_sentence_boundary:
        return False
    if token_count < sentence_boundary_min_tokens or len(text) < 180:
        return False
    if re.search(r"(?:^|\n)\s*\d+\.\s*$", text):
        return False
    if re.search(
        r"\b(?:and|or|but|with|to|for|of|the|a|an|by|in|on|as|at|from|about|into|like)\s*$",
        text,
        flags=re.IGNORECASE,
    ):
        return False
    if text[-1:] in {".", "!", "?"}:
        return True
    return False


@torch.no_grad()
def generate_incremental_response(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    eos_ids: List[int],
    enable_sentence_boundary: bool = True,
    sentence_boundary_min_tokens: int = 60,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
) -> Tuple[str, int, Optional[str]]:
    generated_ids: List[int] = []
    stop_reason: Optional[str] = None
    cur_input_ids = input_ids
    cur_attention_mask = attention_mask

    for _step in range(max_new_tokens):
        out = model(input_ids=cur_input_ids, attention_mask=cur_attention_mask, use_cache=False)
        logits = out.logits[:, -1, :]
        if do_sample:
            temp = max(float(temperature), 1e-6)
            logits = logits / temp
            if top_k and top_k > 0:
                k = min(int(top_k), logits.shape[-1])
                top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
                probs = torch.softmax(top_vals, dim=-1)
                sampled = torch.multinomial(probs, num_samples=1)
                next_id = int(top_idx.gather(-1, sampled).item())
            else:
                probs = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
        else:
            next_id = int(torch.argmax(logits, dim=-1).item())

        if next_id in eos_ids:
            stop_reason = "eos"
            break

        candidate_ids = generated_ids + [next_id]
        candidate_text = tokenizer.decode(candidate_ids, skip_special_tokens=True).strip()
        marker_pos, marker = first_generated_role_marker(candidate_text)
        if marker_pos is not None:
            stop_reason = f"role_marker:{marker}"
            return candidate_text[:marker_pos].strip(), len(generated_ids), stop_reason

        generated_ids = candidate_ids
        next_tensor = torch.tensor([[next_id]], device=cur_input_ids.device, dtype=cur_input_ids.dtype)
        cur_input_ids = torch.cat([cur_input_ids, next_tensor], dim=1)
        cur_attention_mask = torch.cat(
            [cur_attention_mask, torch.ones_like(next_tensor, device=cur_attention_mask.device)],
            dim=1,
        )

        if len(generated_ids) >= max_new_tokens:
            stop_reason = "max_new_tokens"
            break

        if should_stop_generation_text(
            candidate_text,
            len(generated_ids),
            max_new_tokens,
            enable_sentence_boundary=enable_sentence_boundary,
            sentence_boundary_min_tokens=sentence_boundary_min_tokens,
        ):
            stop_reason = "sentence_boundary"
            break

    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    if stop_reason is None and len(generated_ids) >= max_new_tokens:
        stop_reason = "max_new_tokens"
    return text, len(generated_ids), stop_reason


def format_chat_turn(prompt: str, response: str) -> str:
    return f"<|user|>\n{prompt}\n<|assistant|>\n{response}"


def token_logps_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.masked_fill(shift_labels == -100, 0)

    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    valid_mask = (shift_labels != -100).float()
    token_logps = token_logps * valid_mask
    # Per-token mean over response targets, so the threshold is comparable across lengths.
    seq_lengths = valid_mask.sum(dim=-1).clamp(min=1)
    return token_logps.sum(dim=-1) / seq_lengths


@torch.no_grad()
def compute_reference_and_policy_margins(policy_model, ref_model, batch_features):
    chosen = batch_features["chosen"]
    rejected = batch_features["rejected"]

    pol_chosen_logits = policy_model(
        input_ids=chosen["input_ids"],
        attention_mask=chosen["attention_mask"],
    ).logits
    pol_rejected_logits = policy_model(
        input_ids=rejected["input_ids"],
        attention_mask=rejected["attention_mask"],
    ).logits

    ref_device = next(ref_model.parameters()).device
    ref_chosen_logits = ref_model(
        input_ids=chosen["input_ids"].to(ref_device),
        attention_mask=chosen["attention_mask"].to(ref_device),
    ).logits
    ref_rejected_logits = ref_model(
        input_ids=rejected["input_ids"].to(ref_device),
        attention_mask=rejected["attention_mask"].to(ref_device),
    ).logits

    pol_chosen_logps = token_logps_from_logits(pol_chosen_logits, chosen["labels"])
    pol_rejected_logps = token_logps_from_logits(pol_rejected_logits, rejected["labels"])
    ref_chosen_logps = token_logps_from_logits(ref_chosen_logits, chosen["labels"].to(ref_device))
    ref_rejected_logps = token_logps_from_logits(ref_rejected_logits, rejected["labels"].to(ref_device))

    delta_policy = pol_chosen_logps - pol_rejected_logps
    delta_ref = (ref_chosen_logps - ref_rejected_logps).to(delta_policy.device)
    margin_theta = delta_policy - delta_ref

    return {
        "delta_policy": delta_policy,
        "delta_ref": delta_ref,
        "margin_theta": margin_theta,
    }


def right_pad_to_length(tensor: torch.Tensor, target_length: int, pad_value: int):
    if tensor.shape[1] >= target_length:
        return tensor
    pad_width = target_length - tensor.shape[1]
    pad = tensor.new_full((tensor.shape[0], pad_width), pad_value)
    return torch.cat([tensor, pad], dim=1)


def concatenate_chosen_rejected(chosen: dict, rejected: dict):
    target_length = max(chosen["input_ids"].shape[1], rejected["input_ids"].shape[1])
    chosen_input_ids = right_pad_to_length(chosen["input_ids"], target_length, 0)
    rejected_input_ids = right_pad_to_length(rejected["input_ids"], target_length, 0)
    chosen_attention_mask = right_pad_to_length(chosen["attention_mask"], target_length, 0)
    rejected_attention_mask = right_pad_to_length(rejected["attention_mask"], target_length, 0)
    chosen_labels = right_pad_to_length(chosen["labels"], target_length, -100)
    rejected_labels = right_pad_to_length(rejected["labels"], target_length, -100)

    return {
        "input_ids": torch.cat([chosen_input_ids, rejected_input_ids], dim=0),
        "attention_mask": torch.cat([chosen_attention_mask, rejected_attention_mask], dim=0),
        "labels": torch.cat([chosen_labels, rejected_labels], dim=0),
        "batch_size": chosen["input_ids"].shape[0],
    }


def select_adapt_dpo_indices(cfg: RunConfig, stats: dict, eps_hat_prev: float):
    delta_ref = stats["delta_ref"]
    margin_theta = stats["margin_theta"]

    batch_size = delta_ref.shape[0]
    aligned_mask = delta_ref > cfg.adapt_tau
    unaligned_mask = ~aligned_mask

    unaligned_count = int(unaligned_mask.sum().item())
    eps_raw = unaligned_count / max(1, batch_size)
    eps_hat = cfg.adapt_ema_beta * eps_hat_prev + (1.0 - cfg.adapt_ema_beta) * eps_raw

    q_t = math.floor(cfg.adapt_alpha * eps_hat * batch_size)
    q_t = min(q_t, unaligned_count)

    aligned_idx = torch.nonzero(aligned_mask, as_tuple=False).squeeze(-1)
    unaligned_idx = torch.nonzero(unaligned_mask, as_tuple=False).squeeze(-1)

    if q_t > 0 and unaligned_count > 0:
        unaligned_scores = margin_theta[unaligned_idx].abs()
        keep_order = torch.argsort(unaligned_scores, descending=True)
        kept_unaligned_idx = unaligned_idx[keep_order[: unaligned_count - q_t]]
    else:
        kept_unaligned_idx = unaligned_idx

    kept_idx = torch.cat([aligned_idx, kept_unaligned_idx], dim=0)
    kept_idx = kept_idx.sort().values

    return {
        "kept_idx": kept_idx,
        "aligned_idx": aligned_idx,
        "unaligned_idx": unaligned_idx,
        "eps_raw": eps_raw,
        "eps_hat": eps_hat,
        "q_t": q_t,
    }


def select_fixedq_indices(cfg: RunConfig, stats: dict, fixed_q: int):
    margin_theta = stats["margin_theta"]

    batch_size = margin_theta.shape[0]
    all_idx = torch.arange(batch_size, device=margin_theta.device)

    q_t = min(int(fixed_q), max(0, batch_size - 1))

    if q_t > 0 and batch_size > 0:
        scores = margin_theta.abs()
        keep_order = torch.argsort(scores, descending=True)
        kept_idx = all_idx[keep_order[: batch_size - q_t]]
    else:
        kept_idx = all_idx

    kept_idx = kept_idx.sort().values

    return {
        "kept_idx": kept_idx,
        "aligned_idx": torch.empty(0, dtype=torch.long, device=margin_theta.device),
        "unaligned_idx": all_idx,
        "eps_raw": q_t / max(1, batch_size),
        "eps_hat": None,
        "q_t": q_t,
    }


def select_fixedq_full_batch_masks(score_chunks: List[torch.Tensor], fixed_q: int, device: torch.device):
    local_scores = torch.cat([s.detach().to(device) for s in score_chunks], dim=0)
    local_count = torch.tensor([local_scores.numel()], device=device, dtype=torch.long)

    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        count_tensors = [torch.zeros_like(local_count) for _ in range(world_size)]
        dist.all_gather(count_tensors, local_count)
        counts = [int(c.item()) for c in count_tensors]
        max_count = max(counts)
        padded_scores = local_scores.new_full((max_count,), float("-inf"))
        if local_scores.numel() > 0:
            padded_scores[: local_scores.numel()] = local_scores
        gathered = [local_scores.new_full((max_count,), float("-inf")) for _ in range(world_size)]
        dist.all_gather(gathered, padded_scores)
        global_scores = torch.cat([g[:count] for g, count in zip(gathered, counts)], dim=0)
        local_start = sum(counts[:rank])
    else:
        counts = [int(local_count.item())]
        global_scores = local_scores
        local_start = 0

    global_count = int(global_scores.numel())
    q_t = min(int(fixed_q), max(0, global_count - 1))
    keep_global = torch.ones(global_count, dtype=torch.bool, device=device)
    if q_t > 0:
        # Fixed-q drops the q pairs with the smallest absolute policy-reference margin.
        drop_idx = shared_indices(torch.argsort(global_scores, descending=False)[:q_t])
        keep_global[drop_idx] = False

    local_keep_flat = keep_global[local_start : local_start + int(local_count.item())]
    masks = []
    offset = 0
    for scores in score_chunks:
        next_offset = offset + scores.numel()
        masks.append(local_keep_flat[offset:next_offset])
        offset = next_offset

    return {
        "masks": masks,
        "q_t": q_t,
        "global_count": global_count,
        "global_kept": global_count - q_t,
        "eps_raw": q_t / max(1, global_count),
    }





def select_rappo_indices(cfg: RunConfig, stats: dict, fixed_q: int):
    delta_ref = stats["delta_ref"]
    margin_theta = stats["margin_theta"]

    batch_size = delta_ref.shape[0]
    aligned_mask = delta_ref > cfg.adapt_tau
    unaligned_mask = ~aligned_mask

    aligned_idx = torch.nonzero(aligned_mask, as_tuple=False).squeeze(-1)
    unaligned_idx = torch.nonzero(unaligned_mask, as_tuple=False).squeeze(-1)

    unaligned_count = int(unaligned_idx.numel())
    q_t = min(int(fixed_q), max(0, unaligned_count - 1))

    if q_t > 0 and unaligned_count > 0:
        # RAPPO-style: among reference-gated candidates, drop the q pairs with the highest DPO loss.
        unaligned_margins = margin_theta[unaligned_idx]
        unaligned_losses = -F.logsigmoid(cfg.dpo_beta * unaligned_margins)

        drop_order = torch.argsort(unaligned_losses, descending=True)
        drop_idx = unaligned_idx[drop_order[:q_t]]

        keep_mask = torch.ones(unaligned_count, dtype=torch.bool, device=unaligned_idx.device)
        keep_mask[drop_order[:q_t]] = False
        kept_unaligned_idx = unaligned_idx[keep_mask]
    else:
        kept_unaligned_idx = unaligned_idx

    kept_idx = torch.cat([aligned_idx, kept_unaligned_idx], dim=0)
    kept_idx = kept_idx.sort().values

    return {
        "kept_idx": kept_idx,
        "aligned_idx": aligned_idx,
        "unaligned_idx": unaligned_idx,
        "eps_raw": unaligned_count / max(1, batch_size),
        "eps_hat": None,
        "q_t": q_t,
    }



def gather_rank_tensor(local_values: torch.Tensor, device: torch.device):
    """Gather a one-dimensional tensor across ranks and preserve rank slices."""
    local_values = local_values.detach().to(device)
    local_count = torch.tensor(
        [local_values.numel()],
        device=device,
        dtype=torch.long,
    )

    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()

        count_tensors = [
            torch.zeros_like(local_count)
            for _ in range(world_size)
        ]
        dist.all_gather(count_tensors, local_count)
        counts = [int(value.item()) for value in count_tensors]

        padded_length = max(1, max(counts))
        padded = local_values.new_zeros((padded_length,))
        if local_values.numel() > 0:
            padded[: local_values.numel()] = local_values

        gathered = [
            local_values.new_zeros((padded_length,))
            for _ in range(world_size)
        ]
        dist.all_gather(gathered, padded)

        global_values = torch.cat(
            [
                rank_values[:count]
                for rank_values, count in zip(gathered, counts)
            ],
            dim=0,
        )
        local_start = sum(counts[:rank])
    else:
        counts = [int(local_count.item())]
        global_values = local_values
        local_start = 0

    return {
        "global_values": global_values,
        "local_start": local_start,
        "counts": counts,
    }


def split_local_keep_mask(
    local_keep_flat: torch.Tensor,
    score_chunks: List[torch.Tensor],
):
    masks = []
    offset = 0

    for scores in score_chunks:
        next_offset = offset + scores.numel()
        masks.append(local_keep_flat[offset:next_offset])
        offset = next_offset

    if offset != local_keep_flat.numel():
        raise RuntimeError(
            "Local selection-mask length does not match buffered chunks."
        )

    return masks


def select_adapt_full_batch_masks(
    cfg: RunConfig,
    stats_chunks: List[dict],
    eps_hat_prev: float,
    device: torch.device,
):
    local_delta_ref = torch.cat(
        [stats["delta_ref"].detach().to(device) for stats in stats_chunks],
        dim=0,
    )
    local_abs_margin = torch.cat(
        [stats["margin_theta"].detach().abs().to(device) for stats in stats_chunks],
        dim=0,
    )

    gathered_ref = gather_rank_tensor(local_delta_ref, device)
    gathered_margin = gather_rank_tensor(local_abs_margin, device)

    if (
        gathered_ref["counts"] != gathered_margin["counts"]
        or gathered_ref["local_start"] != gathered_margin["local_start"]
    ):
        raise RuntimeError("Distributed AdaPF score gathering is inconsistent.")

    global_delta_ref = gathered_ref["global_values"]
    global_abs_margin = gathered_margin["global_values"]
    global_count = int(global_delta_ref.numel())

    unaligned_mask = global_delta_ref <= cfg.adapt_tau
    unaligned_idx = torch.nonzero(
        unaligned_mask,
        as_tuple=False,
    ).squeeze(-1)
    unaligned_count = int(unaligned_idx.numel())

    eps_raw = unaligned_count / max(1, global_count)
    eps_hat = (
        cfg.adapt_ema_beta * eps_hat_prev
        + (1.0 - cfg.adapt_ema_beta) * eps_raw
    )

    requested_q = math.floor(cfg.adapt_alpha * eps_hat * global_count)
    q_t = min(requested_q, unaligned_count)

    keep_global = torch.ones(
        global_count,
        dtype=torch.bool,
        device=device,
    )

    if q_t > 0:
        candidate_scores = global_abs_margin[unaligned_idx]
        candidate_drop_order = torch.argsort(
            candidate_scores,
            descending=False,
        )
        drop_idx = shared_indices(unaligned_idx[candidate_drop_order[:q_t]])
        keep_global[drop_idx] = False

    local_start = gathered_ref["local_start"]
    local_count = int(local_delta_ref.numel())
    local_keep_flat = keep_global[
        local_start : local_start + local_count
    ]

    score_chunks = [stats["delta_ref"] for stats in stats_chunks]
    masks = split_local_keep_mask(local_keep_flat, score_chunks)

    return {
        "masks": masks,
        "eps_raw": eps_raw,
        "eps_hat": eps_hat,
        "requested_q": requested_q,
        "q_t": q_t,
        "global_count": global_count,
        "global_kept": int(keep_global.sum().item()),
        "global_candidate_count": unaligned_count,
    }


def select_count_matched_static_full_batch_masks(
    cfg: RunConfig,
    stats_chunks: List[dict],
    scheduled_q: int,
    device: torch.device,
):
    local_delta_ref = torch.cat(
        [stats["delta_ref"].detach().to(device) for stats in stats_chunks],
        dim=0,
    )
    local_abs_margin = torch.cat(
        [stats["margin_theta"].detach().abs().to(device) for stats in stats_chunks],
        dim=0,
    )

    gathered_ref = gather_rank_tensor(local_delta_ref, device)
    gathered_margin = gather_rank_tensor(local_abs_margin, device)

    if (
        gathered_ref["counts"] != gathered_margin["counts"]
        or gathered_ref["local_start"] != gathered_margin["local_start"]
    ):
        raise RuntimeError("Distributed count-matched score gathering is inconsistent.")

    global_delta_ref = gathered_ref["global_values"]
    global_abs_margin = gathered_margin["global_values"]
    global_count = int(global_delta_ref.numel())

    if scheduled_q < 0:
        raise RuntimeError(f"count_matched_static scheduled_q must be nonnegative, got {scheduled_q}")

    unaligned_mask = global_delta_ref <= cfg.adapt_tau
    unaligned_idx = torch.nonzero(
        unaligned_mask,
        as_tuple=False,
    ).squeeze(-1)
    unaligned_count = int(unaligned_idx.numel())

    q_t = min(int(scheduled_q), unaligned_count)

    keep_global = torch.ones(
        global_count,
        dtype=torch.bool,
        device=device,
    )

    if q_t > 0:
        candidate_scores = global_abs_margin[unaligned_idx]
        candidate_drop_order = torch.argsort(
            candidate_scores,
            descending=False,
        )
        drop_idx = shared_indices(unaligned_idx[candidate_drop_order[:q_t]])
        keep_global[drop_idx] = False

    local_start = gathered_ref["local_start"]
    local_count = int(local_delta_ref.numel())
    local_keep_flat = keep_global[
        local_start : local_start + local_count
    ]

    score_chunks = [stats["delta_ref"] for stats in stats_chunks]
    masks = split_local_keep_mask(local_keep_flat, score_chunks)

    return {
        "masks": masks,
        "eps_raw": unaligned_count / max(1, global_count),
        "eps_hat": None,
        "requested_q": int(scheduled_q),
        "scheduled_q": int(scheduled_q),
        "q_t": q_t,
        "global_count": global_count,
        "global_kept": int(keep_global.sum().item()),
        "global_candidate_count": unaligned_count,
    }


def select_rappo_full_batch_masks(
    cfg: RunConfig,
    stats_chunks: List[dict],
    fixed_q: int,
    device: torch.device,
):
    local_delta_ref = torch.cat(
        [stats["delta_ref"].detach().to(device) for stats in stats_chunks],
        dim=0,
    )
    local_margin = torch.cat(
        [stats["margin_theta"].detach().to(device) for stats in stats_chunks],
        dim=0,
    )

    gathered_ref = gather_rank_tensor(local_delta_ref, device)
    gathered_margin = gather_rank_tensor(local_margin, device)

    if (
        gathered_ref["counts"] != gathered_margin["counts"]
        or gathered_ref["local_start"] != gathered_margin["local_start"]
    ):
        raise RuntimeError("Distributed RAPPO score gathering is inconsistent.")

    global_delta_ref = gathered_ref["global_values"]
    global_margin = gathered_margin["global_values"]
    global_count = int(global_delta_ref.numel())

    unaligned_mask = global_delta_ref <= cfg.adapt_tau
    unaligned_idx = torch.nonzero(
        unaligned_mask,
        as_tuple=False,
    ).squeeze(-1)
    unaligned_count = int(unaligned_idx.numel())

    q_t = min(int(fixed_q), max(0, unaligned_count - 1))

    keep_global = torch.ones(
        global_count,
        dtype=torch.bool,
        device=device,
    )

    if q_t > 0:
        candidate_losses = -F.logsigmoid(
            cfg.dpo_beta * global_margin[unaligned_idx]
        )
        candidate_drop_order = torch.argsort(
            candidate_losses,
            descending=True,
        )
        drop_idx = shared_indices(unaligned_idx[candidate_drop_order[:q_t]])
        keep_global[drop_idx] = False

    local_start = gathered_ref["local_start"]
    local_count = int(local_delta_ref.numel())
    local_keep_flat = keep_global[
        local_start : local_start + local_count
    ]

    score_chunks = [stats["delta_ref"] for stats in stats_chunks]
    masks = split_local_keep_mask(local_keep_flat, score_chunks)

    return {
        "masks": masks,
        "eps_raw": unaligned_count / max(1, global_count),
        "eps_hat": None,
        "q_t": q_t,
        "global_count": global_count,
        "global_kept": int(keep_global.sum().item()),
        "global_candidate_count": unaligned_count,
    }

def compute_dpo_loss_from_batch(policy_model, ref_model, batch_features, kept_idx, dpo_beta: float):
    chosen = batch_features["chosen"]
    rejected = batch_features["rejected"]

    policy_batch = concatenate_chosen_rejected(chosen, rejected)
    policy_logits = policy_model(
        input_ids=policy_batch["input_ids"],
        attention_mask=policy_batch["attention_mask"],
    ).logits
    batch_size = policy_batch["batch_size"]
    pol_chosen_logits = policy_logits[:batch_size]
    pol_rejected_logits = policy_logits[batch_size:]
    pol_chosen_labels = policy_batch["labels"][:batch_size]
    pol_rejected_labels = policy_batch["labels"][batch_size:]

    with torch.no_grad():
        ref_device = next(ref_model.parameters()).device
        ref_batch = concatenate_chosen_rejected(
            {k: v.to(ref_device) for k, v in chosen.items()},
            {k: v.to(ref_device) for k, v in rejected.items()},
        )
        ref_logits = ref_model(
            input_ids=ref_batch["input_ids"],
            attention_mask=ref_batch["attention_mask"],
        ).logits
        ref_chosen_logits = ref_logits[:batch_size]
        ref_rejected_logits = ref_logits[batch_size:]
        ref_chosen_labels = ref_batch["labels"][:batch_size]
        ref_rejected_labels = ref_batch["labels"][batch_size:]

    pol_chosen_logps = token_logps_from_logits(pol_chosen_logits, pol_chosen_labels)
    pol_rejected_logps = token_logps_from_logits(pol_rejected_logits, pol_rejected_labels)
    ref_chosen_logps = token_logps_from_logits(ref_chosen_logits, ref_chosen_labels)
    ref_rejected_logps = token_logps_from_logits(ref_rejected_logits, ref_rejected_labels)

    delta_policy = pol_chosen_logps - pol_rejected_logps
    delta_ref = (ref_chosen_logps - ref_rejected_logps).to(delta_policy.device)
    margin_theta = delta_policy - delta_ref

    kept_margin = margin_theta[kept_idx]
    losses = -F.logsigmoid(dpo_beta * kept_margin)
    loss = losses.mean()

    return {
        "loss": loss,
        "losses": losses.detach(),
        "margin_theta": margin_theta.detach(),
        "delta_policy": delta_policy.detach(),
        "delta_ref": delta_ref.detach(),
    }

def make_linear_warmup_scheduler(optimizer, num_training_steps: int, warmup_ratio: float = 0.1):
    warmup_steps = int(warmup_ratio * num_training_steps)

    def lr_lambda(current_step: int):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


def load_count_match_schedule(schedule_path: str, total_update_steps: int) -> Dict[int, int]:
    if not schedule_path:
        raise RuntimeError("count_matched_static requires --count_match_schedule_path")
    if not os.path.isfile(schedule_path):
        raise RuntimeError(f"count-matched schedule file not found: {schedule_path}")

    with open(schedule_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    rows = payload.get("schedule", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise RuntimeError("count-matched schedule JSON must be a list or contain a 'schedule' list")

    schedule: Dict[int, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("Each schedule entry must be an object")
        if "step" not in row or "scheduled_q" not in row:
            raise RuntimeError("Each schedule entry must contain step and scheduled_q")
        step = int(row["step"])
        scheduled_q = int(row["scheduled_q"])
        if step < 1:
            raise RuntimeError(f"Invalid schedule step {step}; steps are 1-indexed")
        if scheduled_q < 0:
            raise RuntimeError(f"Invalid negative scheduled_q at step {step}: {scheduled_q}")
        if step in schedule:
            raise RuntimeError(f"Duplicate scheduled step {step}")
        schedule[step] = scheduled_q

    expected = set(range(1, total_update_steps + 1))
    observed = set(schedule.keys())
    if observed != expected:
        missing = sorted(expected - observed)[:10]
        extra = sorted(observed - expected)[:10]
        raise RuntimeError(
            "Schedule step coverage mismatch: "
            f"expected 1..{total_update_steps}, missing={missing}, extra={extra}"
        )

    return schedule


MECHANISM_LOG_COLUMNS = [
    "step",
    "logical_batch_size",
    "candidate_count",
    "epsilon_raw",
    "epsilon_ema",
    "requested_q",
    "scheduled_q",
    "realized_q",
    "cumulative_requested_q",
    "cumulative_scheduled_q",
    "cumulative_realized_q",
]


def init_mechanism_log(path: Optional[str]) -> None:
    if not path or not is_main_process():
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MECHANISM_LOG_COLUMNS)
        writer.writeheader()


def append_mechanism_log(path: Optional[str], row: Dict) -> None:
    if not path or not is_main_process():
        return
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MECHANISM_LOG_COLUMNS)
        writer.writerow({col: row.get(col, "") for col in MECHANISM_LOG_COLUMNS})


def freeze_reference_model(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def subset_batch_features(batch_features, kept_idx):
    return {
        "chosen": {k: v[kept_idx] for k, v in batch_features["chosen"].items()},
        "rejected": {k: v[kept_idx] for k, v in batch_features["rejected"].items()},
        "prompts": [batch_features["prompts"][i] for i in kept_idx.tolist()],
    }

def load_policy_and_reference_models(
    cfg: RunConfig,
    sft_ckpt: str,
    device: torch.device,
    *, tokenizer=None,
):
    dtype = get_dtype(cfg)

    policy_base = load_sft_backbone(
        cfg=cfg,
        sft_ckpt=sft_ckpt,
        dtype=dtype,
    )

    if tokenizer is not None:
        verify_sft_tokenizer(policy_base._preference_sources, tokenizer)

    peft_config = LoraConfig(
        r=cfg.dpo_lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=choose_target_modules(cfg.base_model),
    )
    policy_model = get_peft_model(policy_base, peft_config)
    policy_model.to(device)
    policy_model.gradient_checkpointing_enable()
    policy_model.enable_input_require_grads()
    policy_model.config.use_cache = False

    ref_model = load_sft_backbone(
        cfg=cfg,
        sft_ckpt=sft_ckpt,
        dtype=dtype,
        sources=policy_base._preference_sources,
    )
    ref_model.to(device)
    ref_model = freeze_reference_model(ref_model)

    return policy_model, ref_model



def run_preference_training(cfg: RunConfig, tokenizer, train_ds, sft_ckpt: str, out_dir: str, mode: str = "adapt"):
    assert mode in {"vanilla", "adapt", "fixedq", "rappo", "count_matched_static"}

    check_destination(out_dir)
    local_rank = get_local_rank()
    num_gpus = get_world_size()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    per_gpu_batch = validate_batch_config(cfg)
    policy_model, ref_model = load_policy_and_reference_models(cfg, sft_ckpt, device, tokenizer=tokenizer)
    synchronize_replicas(policy_model, ref_model, seed=cfg.seed)
    policy_model.train()
    ref_model.eval()

    train_loader = make_preference_dataloader(
        train_ds, batch_size=cfg.dpo_batch_size, shuffle=True, seed=cfg.seed,
    )
    grad_accum = cfg.dpo_grad_accum
    total_microbatches = math.ceil(cfg.dpo_epochs * len(train_loader))
    total_update_steps = math.ceil(total_microbatches / grad_accum)
    count_match_schedule = None
    if mode == "count_matched_static":
        count_match_schedule = load_count_match_schedule(
            cfg.count_match_schedule_path,
            total_update_steps=total_update_steps,
        )
    init_mechanism_log(cfg.mechanism_log_path)
    cumulative_requested_q = 0
    cumulative_scheduled_q = 0
    cumulative_realized_q = 0
    if is_main_process():
        print(
            f"[INFO] DPO batch config: requested_global_micro_batch={cfg.dpo_batch_size} "
            f"world_size={num_gpus} per_gpu_batch={per_gpu_batch} "
            f"grad_accum={grad_accum} effective_global_batch={per_gpu_batch * num_gpus * grad_accum}",
            flush=True,
        )

    constant_lr = cfg.optimizer_profile == "adamw_constant_clipped"
    optimizer = AdamW([p for p in policy_model.parameters() if p.requires_grad],
                      lr=cfg.dpo_lr, weight_decay=cfg.dpo_weight_decay)
    scheduler = None if constant_lr else make_linear_warmup_scheduler(optimizer, total_update_steps)
    optimizer.zero_grad(set_to_none=True)

    eps_hat = cfg.adapt_eps_hat_init
    update_step = 0

    shards = logical_shards(train_loader, grad_accum, per_gpu_batch, total_microbatches)
    for chunks, exemplar in shards:
        buffered_features, stats_chunks = prepare_shard(
            chunks, exemplar, cfg, tokenizer, device, policy_model, ref_model, mode,
            build_dpo_batch_features, compute_reference_and_policy_margins,
        )
        if mode == "vanilla":
            sel = keep_all(buffered_features, device)
            eps_hat = 0.0

        elif mode == "fixedq":
            sel = select_fixedq_full_batch_masks(
                [stats["margin_theta"].abs() for stats in stats_chunks], cfg.fixed_q, device,
            )
            sel["global_candidate_count"] = sel["global_count"]
            eps_hat = 0.0

        elif mode == "adapt":
            sel = select_adapt_full_batch_masks(
                cfg=cfg,
                stats_chunks=stats_chunks,
                eps_hat_prev=eps_hat,
                device=device,
            )
            eps_hat = sel["eps_hat"]

        elif mode == "count_matched_static":
            current_step = update_step + 1
            if count_match_schedule is None or current_step not in count_match_schedule:
                raise RuntimeError(f"Missing count-matched schedule entry for step {current_step}")
            sel = select_count_matched_static_full_batch_masks(
                cfg=cfg,
                stats_chunks=stats_chunks,
                scheduled_q=count_match_schedule[current_step],
                device=device,
            )
            eps_hat = (
                cfg.adapt_ema_beta * eps_hat
                + (1.0 - cfg.adapt_ema_beta) * sel["eps_raw"]
            )
            sel["eps_hat"] = eps_hat

        else:
            sel = select_rappo_full_batch_masks(
                cfg=cfg,
                stats_chunks=stats_chunks,
                fixed_q=cfg.fixed_q,
                device=device,
            )
            eps_hat = 0.0

        eps_raw = sel["eps_raw"]
        q_t = sel["q_t"]
        batch_size_for_log = sel["global_count"]
        kept_for_log = sel["global_kept"]
        requested_q_for_log = int(sel.get("requested_q", q_t) or 0)
        scheduled_q_for_log = sel.get("scheduled_q", None)

        logged_loss = retained_update(
            policy_model, ref_model, buffered_features, sel, cfg.dpo_beta,
            subset_batch_features, compute_dpo_loss_from_batch, optimizer, scheduler, device,
            clip_norm=1.0 if constant_lr else None,
        )
        update_step += 1
        cumulative_requested_q += requested_q_for_log
        if scheduled_q_for_log is not None:
            cumulative_scheduled_q += int(scheduled_q_for_log)
        cumulative_realized_q += int(q_t)

        append_mechanism_log(
            cfg.mechanism_log_path,
            {
                "step": int(update_step),
                "logical_batch_size": int(batch_size_for_log),
                "candidate_count": int(sel["global_candidate_count"]),
                "epsilon_raw": float(eps_raw),
                "epsilon_ema": float(eps_hat),
                "requested_q": int(requested_q_for_log),
                "scheduled_q": "" if scheduled_q_for_log is None else int(scheduled_q_for_log),
                "realized_q": int(q_t),
                "cumulative_requested_q": int(cumulative_requested_q),
                "cumulative_scheduled_q": int(cumulative_scheduled_q),
                "cumulative_realized_q": int(cumulative_realized_q),
            },
        )

        if (
            update_step % max(1, cfg.logging_steps) == 0
            and is_main_process()
        ):
            print(
                f"pref step={update_step}/{total_update_steps} "
                f"mode={mode} "
                f"tau={cfg.adapt_tau:.4g} "
                f"alpha={cfg.adapt_alpha:.4g} "
                f"ema_beta={cfg.adapt_ema_beta:.4g} "
                f"fixed_q={cfg.fixed_q} "
                f"kept={int(kept_for_log)} "
                f"batch={int(batch_size_for_log)} "
                f"eps_raw={float(eps_raw):.4f} "
                f"eps_hat={float(eps_hat):.4f} "
                f"q_t={int(q_t)} "
                f"loss={float(logged_loss):.6f}",
                flush=True,
            )


    # Destroy process group before any single-process operations
    was_main = is_main_process()
    if dist.is_initialized():
        dist.destroy_process_group()

    if not was_main:
        sys.exit(0)

    save_policy(policy_model, tokenizer, out_dir, cfg, mode=mode)
    print(f"[INFO] Saved unmerged preference policy to {out_dir}", flush=True)
    return out_dir


def get_tokenizer(model_name: str, padding_side: str = "right"):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok

def get_dtype(cfg: RunConfig):
    if torch.cuda.is_available():
        if cfg.bf16 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if cfg.fp16:
            return torch.float16
    return torch.float32

def choose_target_modules(model_name: str) -> List[str]:
    name = model_name.lower()
    if "llama" in name or "mistral" in name or "qwen" in name:
        return ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    if "phi" in name:
        return ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    return ["q_proj", "v_proj"]

def maybe_subsample(ds: Dataset, n: Optional[int]) -> Dataset:
    if n is None:
        return ds
    n = min(n, len(ds))
    return ds.select(range(n))


# =========================
# Normalizers -> canonical schema:
# prompt, chosen, rejected
# =========================

def normalize_hh_row(ex: Dict) -> Optional[Dict]:
    chosen_full = clean_text(ex.get("chosen", ""))
    rejected_full = clean_text(ex.get("rejected", ""))

    if not chosen_full or not rejected_full:
        return None

    assistant_tag = "\n\nAssistant:"
    human_tag = "\n\nHuman:"

    if assistant_tag in chosen_full:
        idx = chosen_full.rfind(assistant_tag)
        prompt = chosen_full[:idx].strip()
        chosen = chosen_full[idx + len(assistant_tag):].strip()
    else:
        prompt = ""
        chosen = chosen_full

    if assistant_tag in rejected_full:
        idx = rejected_full.rfind(assistant_tag)
        rejected = rejected_full[idx + len(assistant_tag):].strip()
        if not prompt:
            prompt = rejected_full[:idx].strip()
    else:
        rejected = rejected_full

    prompt = prompt.strip()

    if not prompt or not chosen or not rejected:
        return None

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def normalize_pku_row(ex: Dict) -> Optional[Dict]:
    prompt = clean_text(ex.get("prompt", ""))
    r0 = clean_text(ex.get("response_0", ""))
    r1 = clean_text(ex.get("response_1", ""))

    if not prompt or not r0 or not r1:
        return None

    # Use the single overall preference label (better_response_id).
    winner = ex.get("better_response_id", None)
    if winner is None or winner not in [0, 1]:
        return None

    chosen = r0 if winner == 0 else r1
    rejected = r1 if winner == 0 else r0
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def normalize_ultrafeedback_row(ex: Dict) -> Optional[Dict]:
    prompt = clean_text(ex.get("prompt", ex.get("instruction", ex.get("question", ""))))
    chosen = clean_text(ex.get("chosen", ex.get("response_chosen", ex.get("completion_chosen", ""))))
    rejected = clean_text(ex.get("rejected", ex.get("response_rejected", ex.get("completion_rejected", ""))))

    if not chosen and "completions" in ex and isinstance(ex["completions"], list):
        comps = ex["completions"]
        chosen_idx = ex.get("chosen_id", ex.get("chosen_index", None))
        rejected_idx = ex.get("rejected_id", ex.get("rejected_index", None))
        if chosen_idx is not None and rejected_idx is not None:
            chosen = clean_text(comps[chosen_idx].get("response", comps[chosen_idx].get("text", "")))
            rejected = clean_text(comps[rejected_idx].get("response", comps[rejected_idx].get("text", "")))

    if not prompt or not chosen or not rejected:
        return None

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def normalize_helpsteer2_row(ex: Dict) -> Optional[Dict]:
    prompt = clean_text(
        ex.get("prompt", ex.get("instruction", ex.get("question", "")))
    )

    # HelpSteer2 preference format
    r1 = clean_text(ex.get("response_1", ""))
    r2 = clean_text(ex.get("response_2", ""))
    pref_strength = ex.get("preference_strength", None)

    if prompt and r1 and r2 and pref_strength is not None:
        # 0 means tie / about the same -> skip for DPO pairwise training
        if pref_strength == 0:
            return None
        chosen = r2 if pref_strength > 0 else r1
        rejected = r1 if pref_strength > 0 else r2
        if chosen != rejected:
            return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

    # Fallbacks for any alternate formatting
    chosen = clean_text(
        ex.get("chosen", ex.get("response_chosen", ex.get("chosen_response", "")))
    )
    rejected = clean_text(
        ex.get("rejected", ex.get("response_rejected", ex.get("rejected_response", "")))
    )

    if (not chosen or not rejected) and "responses" in ex and isinstance(ex["responses"], list):
        responses = ex["responses"]
        pref = ex.get("preference", ex.get("label", ex.get("winner", None)))

        if pref in [0, 1] and len(responses) >= 2:
            r0 = responses[0]
            r1_alt = responses[1]

            if isinstance(r0, dict):
                r0 = clean_text(r0.get("text", r0.get("response", r0.get("content", ""))))
            else:
                r0 = clean_text(str(r0))

            if isinstance(r1_alt, dict):
                r1_alt = clean_text(r1_alt.get("text", r1_alt.get("response", r1_alt.get("content", ""))))
            else:
                r1_alt = clean_text(str(r1_alt))

            chosen = r0 if pref == 0 else r1_alt
            rejected = r1_alt if pref == 0 else r0

    if not prompt or not chosen or not rejected or chosen == rejected:
        return None

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def normalize_dataset_rows(ds: Dataset, dataset_name: str) -> Dataset:
    rows = []
    for ex in ds:
        if dataset_name == "anthropic_hh":
            row = normalize_hh_row(ex)
        elif dataset_name == "ultrafeedback":
            row = normalize_ultrafeedback_row(ex)
        elif dataset_name == "pku_saferlhf":
            row = normalize_pku_row(ex)
        elif dataset_name == "helpsteer2":
            row = normalize_helpsteer2_row(ex)
        else:
            raise ValueError(f"Unknown dataset_name={dataset_name}")

        if row is not None:
            rows.append(row)

    return Dataset.from_pandas(pd.DataFrame(rows), preserve_index=False)


# =========================
# Raw dataset load
# =========================

def load_raw_dataset(cfg: RunConfig) -> DatasetDict:
    name = cfg.dataset_name
    path = cfg.dataset_path

    if name == "anthropic_hh":
        ds_id = path or "Anthropic/hh-rlhf"
        return load_dataset(ds_id)

    if name == "ultrafeedback":
        # Use the binarized UltraFeedback preference dataset.
        ds_id = path or "argilla/ultrafeedback-binarized-preferences-cleaned"
        return load_dataset(ds_id)

    if name == "pku_saferlhf":
        ds_id = path or "PKU-Alignment/PKU-SafeRLHF"
        return load_dataset(ds_id)

    if name == "helpsteer2":
        # Use the preference portion of nvidia/HelpSteer2.
        ds_id = path or "nvidia/HelpSteer2"
        try:
            return load_dataset(ds_id, data_dir="preference")
        except Exception:
            return load_dataset(ds_id)

    raise ValueError(f"Unknown dataset_name={name}")


# =========================
# Build train/test only
# =========================

def build_train_test(cfg: RunConfig) -> DatasetDict:
    raw = load_raw_dataset(cfg)
    print("diagnostic raw dataset object:", raw)
    name = cfg.dataset_name

    if name == "anthropic_hh":
        train_raw = raw["train"]
        test_raw = raw["test"] if "test" in raw else raw["validation"]
        print("diagnostic raw split sizes:", {
            "train_raw": len(train_raw),
            "test_raw": len(test_raw),
        })

    elif name == "pku_saferlhf":
        train_raw = raw["train"]
        test_raw = raw["test"]

    elif name == "ultrafeedback":
        # Random 90/10 split; the dataset has no test split.
        if "train" in raw:
            full = raw["train"]
        else:
            first_key = list(raw.keys())[0]
            full = raw[first_key]
        full = full.shuffle(seed=cfg.seed)
        split = full.train_test_split(
            test_size=cfg.ultrafeedback_test_ratio,
            seed=cfg.seed,
            shuffle=True
        )
        train_raw = split["train"]
        test_raw = split["test"]

    elif name == "helpsteer2":
        if "train" in raw and "validation" in raw:
            train_raw = raw["train"]
            test_raw = raw["validation"]
        elif "train" in raw and "test" in raw:
            train_raw = raw["train"]
            test_raw = raw["test"]
        else:
            first_key = list(raw.keys())[0]
            full = raw[first_key]
    
            # If preference data is provided in one split with an internal "split" column,
            # separate train/validation from that column.
            if "split" in full.column_names:
                train_raw = full.filter(lambda ex: ex["split"] == "train")
                val_raw = full.filter(lambda ex: ex["split"] in ["val", "validation", "test"])
                if len(val_raw) > 0:
                    test_raw = val_raw
                else:
                    split = full.train_test_split(test_size=448, seed=cfg.seed, shuffle=True)
                    train_raw = split["train"]
                    test_raw = split["test"]
            else:
                split = full.train_test_split(test_size=448, seed=cfg.seed, shuffle=True)
                train_raw = split["train"]
                test_raw = split["test"]
    
        print("diagnostic raw split sizes:", {
            "train_raw": len(train_raw),
            "test_raw": len(test_raw),
            "raw_keys": list(raw.keys()),
        })
    
    else:
        raise ValueError(f"Unknown dataset_name={name}")

    train_norm = normalize_dataset_rows(train_raw, name)
    test_norm = normalize_dataset_rows(test_raw, name)

    print("diagnostic normalized sizes:", {
        "dataset": name,
        "train_norm": len(train_norm),
        "test_norm": len(test_norm),
    })

    if len(train_norm) == 0 or len(test_norm) == 0:
        raise ValueError(
            f"After normalization, dataset '{name}' is empty: "
            f"train_norm={len(train_norm)}, test_norm={len(test_norm)}"
        )


    train_norm = maybe_subsample(train_norm, cfg.train_size)
    test_norm = maybe_subsample(test_norm, cfg.test_size)

    return DatasetDict({"train": train_norm, "test": test_norm})


# =========================
# SFT prep
# =========================

def prepare_sft_dataset(ds: Dataset) -> Dataset:
    rows = [{"text": format_chat_turn(ex["prompt"], ex["chosen"])} for ex in ds]
    return Dataset.from_pandas(pd.DataFrame(rows), preserve_index=False)


# =========================
# Train
# =========================

def load_base_model(cfg: RunConfig):
    dtype = get_dtype(cfg)
    identity = base_identity(cfg.base_model)
    model = load_full_model(cfg.base_model, dtype, revision=identity.get("revision"))
    model._sft_base_identity = identity
    model.config.use_cache = False
    return model


def run_sft(cfg: RunConfig, tokenizer, train_ds: Dataset, out_dir: str) -> str:
    require_single_process()
    if torch.cuda.device_count() > 1:
        raise ValueError("Expose one CUDA device for single-process SFT")
    ensure_dir(out_dir)

    model = load_base_model(cfg)
    model.config.use_cache = False

    train_sft = prepare_sft_dataset(train_ds)
    if is_main_process():
        num_gpus = get_world_size()
        print(
            f"[INFO] SFT batch config: per_gpu_batch={cfg.sft_batch_size} "
            f"world_size={num_gpus} grad_accum={cfg.sft_grad_accum} "
            f"effective_global_batch={cfg.sft_batch_size * num_gpus * cfg.sft_grad_accum}",
            flush=True,
        )

    peft_config = None
    if cfg.sft_lora_rank > 0:
        peft_config = LoraConfig(
            r=cfg.sft_lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=choose_target_modules(cfg.base_model),
        )

    args = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=cfg.sft_epochs,
        learning_rate=cfg.sft_lr,
        per_device_train_batch_size=cfg.sft_batch_size,
        gradient_accumulation_steps=cfg.sft_grad_accum,
        weight_decay=cfg.sft_weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy="epoch",
        eval_strategy="no",
        save_total_limit=cfg.save_total_limit,
        bf16=cfg.bf16 and torch.cuda.is_bf16_supported(),
        fp16=cfg.fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        report_to="none",
        deepspeed=None,
        remove_unused_columns=False,
        max_length=cfg.max_length,
        dataset_text_field="text",
    )

    trainer_kwargs = dict(
        model=model,
        processing_class=tokenizer,
        args=args,
        train_dataset=train_sft,
    )

    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()

    if dist.is_initialized():
        dist.barrier()

    if is_main_process():
        trained_model = trainer.model
        if peft_config is not None:
            trained_model = trained_model.merge_and_unload()

        trained_model.config.use_cache = True
        trained_model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        record_sft(out_dir, model._sft_base_identity, tokenizer)

    if dist.is_initialized():
        dist.barrier()

    del trainer, model
    torch.cuda.empty_cache()
    gc.collect()

    return out_dir

# =========================
# Test generation only
# =========================

@torch.no_grad()
def generate_outputs(cfg: RunConfig, tokenizer, model_dir: str, test_ds: Dataset, out_path: str,
                     *, sft_sanity=False):
    dtype = get_dtype(cfg)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if sft_sanity:
        model = load_sft_backbone(cfg, model_dir, dtype).to(device)
    else:
        sft_dir = cfg.pretrained_sft_dir or os.path.join(cfg.output_dir, "sft_ckpt")
        model, tokenizer = load_policy(model_dir, cfg, sft_dir, dtype, device, tokenizer=tokenizer)
    write_responses(sys.modules[__name__], model, cfg, tokenizer, test_ds, out_path)


def jsonl_to_csv(jsonl_path: str, csv_path: str):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def save_jsonl(rows: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ensure_candidate_name(cfg: RunConfig) -> str:
    if cfg.candidate_name:
        return cfg.candidate_name

    if cfg.pref_mode == "adapt":
        return (
            f"adapt_tau{cfg.adapt_tau:g}"
            f"_alpha{cfg.adapt_alpha:g}"
            f"_beta{cfg.adapt_ema_beta:g}"
        )

    if cfg.pref_mode in {"fixedq", "rappo"}:
        return f"{cfg.pref_mode}_q{cfg.fixed_q}_tau{cfg.adapt_tau:g}"

    return cfg.pref_mode


def build_reward_text(prompt: str, response: str) -> str:
    return f"<|user|>\n{prompt}\n<|assistant|>\n{response}"


@torch.no_grad()
def score_with_reward_model(
    cfg: RunConfig,
    texts: List[str],
) -> List[float]:
    tok = AutoTokenizer.from_pretrained(cfg.reward_model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.reward_model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    scores = []
    device = next(model.parameters()).device

    for i in range(0, len(texts), cfg.reward_batch_size):
        batch = texts[i:i + cfg.reward_batch_size]
        toks = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=cfg.reward_max_length,
            return_tensors="pt",
        ).to(device)

        out = model(**toks)
        logits = out.logits

        logits = logits.detach().float().cpu()

        if logits.ndim == 0:
            batch_scores = [float(logits.item())]
        elif logits.ndim == 1:
            batch_scores = [float(x) for x in logits.tolist()]
        elif logits.ndim == 2:
            if logits.shape[1] == 1:
                batch_scores = [float(x) for x in logits[:, 0].tolist()]
            else:
                # If the reward model returns multiple logits, keep the first one.
                batch_scores = [float(x) for x in logits[:, 0].tolist()]
        else:
            raise ValueError(f"Unexpected reward-model logits shape: {tuple(logits.shape)}")

        scores.extend(batch_scores)

    del model
    torch.cuda.empty_cache()
    gc.collect()

    return scores


def evaluate_avg_reward(cfg: RunConfig, generations_path: str, out_dir: str) -> Dict:
    rows = load_jsonl(generations_path)
    texts = [build_reward_text(r["prompt"], r["generated"]) for r in rows]
    scores = score_with_reward_model(cfg, texts)

    for r, s in zip(rows, scores):
        r["avg_reward_score"] = float(s)

    candidate_name = ensure_candidate_name(cfg)

    per_example_csv = os.path.join(
        out_dir, f"avg_reward_per_example_{candidate_name}.csv"
    )
    pd.DataFrame(rows).to_csv(per_example_csv, index=False)

    summary = {
        "mode": candidate_name,
        "n": len(rows),
        "avg_reward_mean": float(np.mean(scores)) if scores else 0.0,
        "avg_reward_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "reward_model_name": cfg.reward_model_name,
        "source_generations": generations_path,
    }

    pd.DataFrame([summary]).to_csv(
        os.path.join(out_dir, f"avg_reward_summary_{candidate_name}.csv"),
        index=False
    )
    return summary



def evaluate_all_outputs(
    cfg: RunConfig,
    generations_path: str,
    out_dir: str,
) -> Dict:
    ensure_dir(out_dir)
    final = {
        "mode": ensure_candidate_name(cfg),
        "pref_mode": cfg.pref_mode,
        "fixed_q": cfg.fixed_q,
        "adapt_tau": cfg.adapt_tau,
        "adapt_alpha": cfg.adapt_alpha,
        "adapt_ema_beta": cfg.adapt_ema_beta,
        "avg_reward": None,
        "wintie": None,
    }

    if cfg.eval_avg_reward:
        final["avg_reward"] = evaluate_avg_reward(cfg, generations_path, out_dir)

    candidate_name = ensure_candidate_name(cfg)
    save_json(final, os.path.join(out_dir, f"evaluation_summary_{candidate_name}.json"))
    return final


# =========================
# CLI
# =========================

def parse_args() -> RunConfig:
    p = argparse.ArgumentParser()

    p.add_argument("--dataset_name", type=str, required=True,
                   choices=["anthropic_hh", "ultrafeedback", "pku_saferlhf", "helpsteer2"])
    p.add_argument("--dataset_path", type=str, default=None)
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--ultrafeedback_test_ratio", type=float, default=0.10)

    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=256)

    p.add_argument("--sft_epochs", type=float, default=1.0)
    p.add_argument("--sft_lr", type=float, default=1e-5)
    p.add_argument("--sft_batch_size", type=int, default=96)
    p.add_argument("--sft_grad_accum", type=int, default=1)
    p.add_argument("--sft_weight_decay", type=float, default=0.0)

    p.add_argument("--dpo_epochs", type=float, default=1.0)
    p.add_argument("--dpo_lr", type=float, default=5e-5)
    p.add_argument("--dpo_beta", type=float, default=0.1)
    p.add_argument("--dpo_batch_size", type=int, default=32)
    p.add_argument("--dpo_grad_accum", type=int, default=1)
    p.add_argument("--optimizer_profile", choices=["adamw_warmup", "adamw_constant_clipped"], default="adamw_warmup")
    p.add_argument("--dpo_weight_decay", type=float, default=None)

    p.add_argument("--adapt_alpha", type=float, default=0.5)
    p.add_argument("--adapt_ema_beta", type=float, default=0.9)
    p.add_argument("--adapt_tau", type=float, default=1.0)
    p.add_argument("--adapt_eps_hat_init", type=float, default=0.5)


    p.add_argument("--sft_lora_rank", type=int, default=0)
    p.add_argument("--dpo_lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=100)

    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--logging_steps", type=int, default=10)

    p.add_argument("--train_size", type=int, default=None)
    p.add_argument("--test_size", type=int, default=None)

    p.add_argument("--pref_mode", type=str, choices=["adapt", "vanilla", "fixedq", "rappo", "count_matched_static"], default="adapt")
    p.add_argument("--fixed_q", type=int, default=4)
    p.add_argument("--count_match_schedule_path", type=str, default=None)
    p.add_argument("--mechanism_log_path", type=str, default=None)

    p.add_argument("--eval_avg_reward", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--reward_model_name", type=str, default="LxzGordon/URM-LLaMa-3.1-8B")
    p.add_argument("--reward_batch_size", type=int, default=8)
    p.add_argument("--reward_max_length", type=int, default=1024)
    p.add_argument("--candidate_name", type=str, default=None)

    p.add_argument("--save_generations_csv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--delete_dpo_ckpt_after_eval", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--pretrained_sft_dir", type=str, default=None)
    p.add_argument("--sft_only", action="store_true", default=False)
    p.add_argument("--eval_only", action="store_true", default=False)
    p.add_argument("--sft_base_unverified", action="store_true", default=False,
                   help="Use an SFT LoRA whose recorded base path cannot be matched to --base_model")
    p.add_argument("--skip_eval", action="store_true", default=False)
    p.add_argument("--generation_sanity_check", action="store_true", default=False)
    p.add_argument("--generation_sanity_n", type=int, default=20)
    p.add_argument("--deepspeed_config", type=str, default=None)

    p.add_argument("--preference_padding_side", choices=["left", "right"], default="left")
    a = p.parse_args()

    return RunConfig(
        dataset_name=a.dataset_name,
        output_dir=a.output_dir,
        dataset_path=a.dataset_path,
        base_model=a.base_model,
        seed=a.seed,
        ultrafeedback_test_ratio=a.ultrafeedback_test_ratio,
        max_length=a.max_length,
        max_prompt_length=a.max_prompt_length,
        preference_padding_side=a.preference_padding_side,
        max_new_tokens=a.max_new_tokens,
        sft_epochs=a.sft_epochs,
        sft_lr=a.sft_lr,
        sft_batch_size=a.sft_batch_size,
        sft_grad_accum=a.sft_grad_accum,
        sft_weight_decay=a.sft_weight_decay,
        dpo_epochs=a.dpo_epochs,
        dpo_lr=a.dpo_lr,
        dpo_beta=a.dpo_beta,
        dpo_batch_size=a.dpo_batch_size,
        dpo_grad_accum=a.dpo_grad_accum,
        optimizer_profile=a.optimizer_profile,
        dpo_weight_decay=a.dpo_weight_decay,
        sft_lora_rank=a.sft_lora_rank,
        dpo_lora_rank=a.dpo_lora_rank,
        lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,
        do_sample=a.do_sample,
        temperature=a.temperature,
        top_k=a.top_k,
        bf16=a.bf16,
        fp16=a.fp16,
        gradient_checkpointing=not a.no_gradient_checkpointing,
        logging_steps=a.logging_steps,
        train_size=a.train_size,
        test_size=a.test_size,
        adapt_alpha=a.adapt_alpha,
        adapt_ema_beta=a.adapt_ema_beta,
        adapt_tau=a.adapt_tau,
        adapt_eps_hat_init=a.adapt_eps_hat_init,
        pref_mode=a.pref_mode,
        fixed_q=a.fixed_q,
        count_match_schedule_path=a.count_match_schedule_path,
        mechanism_log_path=a.mechanism_log_path,
        eval_avg_reward=a.eval_avg_reward,
        reward_model_name=a.reward_model_name,
        reward_batch_size=a.reward_batch_size,
        reward_max_length=a.reward_max_length,
        candidate_name=a.candidate_name,
        save_generations_csv=a.save_generations_csv,
        delete_dpo_ckpt_after_eval=a.delete_dpo_ckpt_after_eval,
        pretrained_sft_dir=a.pretrained_sft_dir,
        sft_only=a.sft_only,
        eval_only=a.eval_only,
        sft_base_unverified=a.sft_base_unverified,
        skip_eval=a.skip_eval,
        generation_sanity_check=a.generation_sanity_check,
        generation_sanity_n=a.generation_sanity_n,
        deepspeed_config=a.deepspeed_config,
    )


# =========================
# Main
# =========================

def main():
    cfg = parse_args()
    init_distributed()
    validate_batch_config(cfg)
    if cfg.pretrained_sft_dir and not has_model_checkpoint(cfg.pretrained_sft_dir):
        raise ValueError("The specified shared SFT checkpoint is missing or incomplete")
    if get_world_size() > 1:
        if cfg.sft_only or cfg.eval_only or cfg.generation_sanity_check:
            raise ValueError("Only preference training supports a multi-process launch")
        if not has_model_checkpoint(cfg.pretrained_sft_dir):
            raise ValueError("Multi-process preference training requires an existing SFT checkpoint")
    ensure_dir(cfg.output_dir)
    seed_everything(cfg.seed)

    sft_dir = cfg.pretrained_sft_dir or os.path.join(cfg.output_dir, "sft_ckpt")
    if cfg.eval_only:
        if cfg.sft_only or cfg.generation_sanity_check:
            raise ValueError("Evaluation-only requires a saved preference policy")
        if not has_model_checkpoint(sft_dir):
            raise ValueError("Evaluation-only requires the original SFT checkpoint")
        policy_manifest(os.path.join(cfg.output_dir, "dpo_ckpt"), cfg)
        tokenizer_dpo = None  # Loaded from the verified preference bundle.
    else:
        tokenizer_sft = get_tokenizer(cfg.base_model, padding_side="right")
        tokenizer_dpo = get_tokenizer(cfg.base_model, padding_side="left")
        if is_main_process():
            save_json(asdict(cfg), os.path.join(cfg.output_dir, "run_config.json"))

    splits = build_train_test(cfg)

    # Only rank 0 writes shared dataset artifacts. Simultaneous writes from
    # multiple ranks can race and corrupt the same files.
    if is_main_process() and not cfg.eval_only:
        splits["train"].to_parquet(
            os.path.join(cfg.output_dir, "train_norm.parquet")
        )
        splits["test"].to_parquet(
            os.path.join(cfg.output_dir, "test_norm.parquet")
        )
        save_json(
            {
                "dataset_name": cfg.dataset_name,
                "train_n": len(splits["train"]),
                "test_n": len(splits["test"]),
            },
            os.path.join(cfg.output_dir, "split_sizes.json"),
        )

    if dist.is_initialized():
        dist.barrier()

    if cfg.generation_sanity_check:
        if not has_model_checkpoint(sft_dir):
            raise RuntimeError(
                f"--generation_sanity_check requires a valid SFT checkpoint at {sft_dir}; "
                "refusing to train during the sanity check."
            )
        if is_main_process():
            print(f"[INFO] generation_sanity_check=True — using checkpoint at {sft_dir}", flush=True)
            n = min(int(cfg.generation_sanity_n), len(splits["test"]))
            sanity_ds = splits["test"].select(range(n))
            sanity_jsonl = os.path.join(cfg.output_dir, "generation_sanity_outputs.jsonl")
            generate_outputs(
                cfg=cfg,
                tokenizer=tokenizer_dpo,
                model_dir=sft_dir,
                test_ds=sanity_ds,
                out_path=sanity_jsonl,
                sft_sanity=True,
            )
            if cfg.save_generations_csv:
                jsonl_to_csv(sanity_jsonl, os.path.join(cfg.output_dir, "generation_sanity_outputs.csv"))
            stats_path = os.path.splitext(sanity_jsonl)[0] + "_artifact_stats.json"
            print(json.dumps({
                "status": "generation_sanity_done",
                "dataset_name": cfg.dataset_name,
                "output_dir": cfg.output_dir,
                "checkpoint": sft_dir,
                "n": n,
                "generations_jsonl": sanity_jsonl,
                "artifact_stats": stats_path,
            }, indent=2), flush=True)
        return

    if has_model_checkpoint(sft_dir):
        if is_main_process():
            print(f"[INFO] Reusing valid SFT checkpoint at {sft_dir}", flush=True)
    else:
        if cfg.eval_only or cfg.pretrained_sft_dir or (os.path.isdir(sft_dir) and os.listdir(sft_dir)):
            raise ValueError(f"Missing or incomplete SFT checkpoint: {sft_dir}")
        if is_main_process():
            print(f"[INFO] Training SFT and saving checkpoint at {sft_dir}", flush=True)
        run_sft(cfg, tokenizer_sft, splits["train"], sft_dir)
        if not has_model_checkpoint(sft_dir):
            raise RuntimeError(f"SFT training finished but no valid model checkpoint was found at {sft_dir}")

    if cfg.sft_only:
        print(f"[INFO] sft_only=True — checkpoint saved at {sft_dir}. Exiting.", flush=True)
        return

    dpo_dir = os.path.join(cfg.output_dir, "dpo_ckpt")

    if not cfg.eval_only:
        run_preference_training(cfg, tokenizer_dpo, splits["train"], sft_dir, dpo_dir, mode=cfg.pref_mode)
    else:
        print(f"[INFO] eval_only=True — skipping DPO training, using existing checkpoint at {dpo_dir}", flush=True)
    
    if cfg.skip_eval:
        print("[INFO] skip_eval=True — skipping generation and evaluation.", flush=True)
        return

    # Only rank 0 does generation, eval, and file I/O
    if is_main_process():
        generations_jsonl = os.path.join(cfg.output_dir, "test_generations.jsonl")
        generate_outputs(
            cfg=cfg,
            tokenizer=tokenizer_dpo,
            model_dir=dpo_dir,
            test_ds=splits["test"],
            out_path=generations_jsonl,
        )

        if cfg.save_generations_csv:
            jsonl_to_csv(generations_jsonl, os.path.join(cfg.output_dir, "test_generations.csv"))

        eval_dir = os.path.join(cfg.output_dir, "eval")
        eval_summary = evaluate_all_outputs(
            cfg=cfg,
            generations_path=generations_jsonl,
            out_dir=eval_dir,
        )

        if cfg.delete_dpo_ckpt_after_eval:
            shutil.rmtree(dpo_dir, ignore_errors=True)

        candidate_name = ensure_candidate_name(cfg)

        print(json.dumps({
        "status": "done",
        "dataset_name": cfg.dataset_name,
        "output_dir": cfg.output_dir,
        "train_n": len(splits["train"]),
        "test_n": len(splits["test"]),
        "pref_mode": cfg.pref_mode,
        "fixed_q": cfg.fixed_q,
        "adapt_tau": cfg.adapt_tau,
        "adapt_alpha": cfg.adapt_alpha,
        "adapt_ema_beta": cfg.adapt_ema_beta,
        "eval_avg_reward": cfg.eval_avg_reward,
        "evaluation_summary_path": os.path.join(
            eval_dir, f"evaluation_summary_{candidate_name}.json"
        ),
            "avg_reward_summary_path": os.path.join(
                eval_dir, f"avg_reward_summary_{candidate_name}.csv"
            ) if cfg.eval_avg_reward else None,
        }, indent=2))

    # Process group already destroyed before save; no barrier needed here


if __name__ == "__main__":
    main()
