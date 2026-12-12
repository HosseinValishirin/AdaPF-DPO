from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import platform
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PKG = Path(__file__).resolve().parent
URM_MODEL = "LxzGordon/URM-LLaMa-3.1-8B"
URM_REVISION = "5344f0f4eb1ad2f8e5775c8a17bdc7f4819b49ec"
PAIRRM_MODEL_ID = "llm-blender/PairRM"
PAIRRM_REVISION = "5b880cc73776ac75a835b3e0bd5169bcb5be013b"
DEBERTA_MODEL_ID = "microsoft/deberta-v3-large"
DEBERTA_REVISION = "64a8c8eab3e352a784c658aef62be1662607476f"
EXPECTED_GENERATIONS = 352
BOOTSTRAP_B = 5000
BOOTSTRAP_SEED = 20260906
MARKER_RE = re.compile(r"<\|[^|<>\r\n]+\|>|^[ \t]*(?:User|Assistant|Human|System|Bot):", re.I | re.M)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_id(row: dict[str, Any]) -> str:
    payload = {
        "prompt": row.get("prompt", ""),
        "generation_prompt": row.get("generation_prompt", ""),
        "chosen": row.get("chosen", ""),
        "rejected": row.get("rejected", ""),
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def build_reward_text(prompt: str, response: str) -> str:
    return f"<|user|>\n{prompt}\n<|assistant|>\n{response}"


def repeated_ngram(text: str, n: int = 4) -> bool:
    words = text.lower().split()
    if len(words) < n + 1:
        return False
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return bool(grams) and len(set(grams)) < len(grams) * 0.8


@torch.no_grad()
def score_urm(inv: list[dict[str, Any]], batch_size: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tok = AutoTokenizer.from_pretrained(URM_MODEL, revision=URM_REVISION, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        URM_MODEL,
        revision=URM_REVISION,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    device = next(model.parameters()).device
    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for item in inv:
        rows = read_jsonl(Path(item["generation_jsonl"]))
        texts = [build_reward_text(str(r.get("prompt", "")), str(r.get("generated", "") or "")) for r in rows]
        scores: list[float] = []
        for start in range(0, len(texts), batch_size):
            toks = tok(texts[start:start + batch_size], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            logits = model(**toks).logits.detach().float().cpu()
            vals = logits[:, 0].tolist() if logits.ndim == 2 else logits.view(-1).tolist()
            scores.extend(float(x) for x in vals)
        summaries.append({
            "seed": item["seed"],
            "method": item["method"],
            "run_id": item["run_id"],
            "n": len(scores),
            "urm": statistics.fmean(scores),
            "urm_sd": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "generation_sha256": sha256_file(Path(item["generation_jsonl"])),
        })
        for idx, (row, score) in enumerate(zip(rows, scores)):
            details.append({
                "seed": item["seed"],
                "method": item["method"],
                "run_id": item["run_id"],
                "example_index": idx,
                "prompt_id": prompt_id(row),
                "urm": score,
            })
        print(f"[URM] {item['run_id']} {summaries[-1]['urm']:.6f}", flush=True)
    del model
    torch.cuda.empty_cache()
    write_csv(PKG / "evaluation/urm_run_summary.csv", summaries)
    write_csv(PKG / "evaluation/urm_per_example_scores.csv", details)
    return summaries, details


def load_pairrm(path: Path):
    import llm_blender  # type: ignore

    blender = llm_blender.Blender()
    blender.loadranker(str(path), device="cuda" if torch.cuda.is_available() else "cpu")
    return blender


def decide(rank_pair: Any) -> str:
    first, second = list(rank_pair)
    if first == second:
        return "tie"
    return "a" if first < second else "b"


def quality(inv: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in inv:
        gens = read_jsonl(Path(item["generation_jsonl"]))
        lengths = [int(r.get("generated_new_tokens") or 0) for r in gens]
        texts = [str(r.get("generated", "") or "") for r in gens]
        rows.append({
            "seed": item["seed"],
            "method": item["method"],
            "run_id": item["run_id"],
            "n": len(gens),
            "empty_rate": sum(len(t.strip()) == 0 for t in texts) / len(texts),
            "very_short_rate": sum(x <= 5 for x in lengths) / len(lengths),
            "near_cap_rate": sum(x >= 250 for x in lengths) / len(lengths),
            "repeated_ngram_rate": sum(repeated_ngram(t) for t in texts) / len(texts),
            "marker_artifact_rate": sum(bool(MARKER_RE.search(t)) for t in texts) / len(texts),
            "mean_length": statistics.fmean(lengths),
            "median_length": statistics.median(lengths),
        })
    write_csv(PKG / "evaluation/quality_diagnostics.csv", rows)
    return rows
