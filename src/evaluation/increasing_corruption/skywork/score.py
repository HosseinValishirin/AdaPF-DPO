#!/usr/bin/env python3
"""Resumable Skywork reward scoring of fixed inputs. Requires a CUDA GPU."""
import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"
ADAPTIVE_INPUTS = Path(os.environ["ADAPTIVE_INPUTS"])
FIXED_INPUTS = Path(os.environ["FIXED_INPUTS"])


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def identity(r):
    return (r["prompt"], r["generation_prompt"], r["chosen"], r["rejected"])


def main():
    assert torch.cuda.is_available(), "GPU allocation missing"
    manifest = json.loads((ROOT / "model_manifest.json").read_text())
    assert manifest["revision"] == REVISION
    expected = {(int(r["seed"]), r["method"]): r["sha256"] for r in json.loads((ROOT / "input_manifest.json").read_text())}
    rows = []
    observed = []
    for seed in range(42, 47):
        apath = ADAPTIVE_INPUTS / f"seed{seed}/test_generations.jsonl"
        bpath = FIXED_INPUTS / f"seed{seed}/test_generations.jsonl"
        for method, path in (("adapf", apath), ("cm_fixedq", bpath)):
            digest = sha_file(path)
            assert digest == expected[seed, method], (path, digest, expected[seed, method])
            observed.append({"seed": seed, "method": method, "source": str(path), "sha256": digest})
        a, b = read_jsonl(apath), read_jsonl(bpath)
        ia, ib = list(map(identity, a)), list(map(identity, b))
        assert len(a) == len(b) == len(set(ia)) == len(set(ib)) == 352
        assert ia == ib, seed
        for i, (ar, br) in enumerate(zip(a, b)):
            prompt_hash = hashlib.sha256(ar["prompt"].encode()).hexdigest()
            for method, r in (("adapf", ar), ("cm_fixedq", br)):
                rows.append((seed, i, method, prompt_hash, str(r.get("generated", "") or ""), ar["prompt"]))
    assert len(rows) == 3520
    (ROOT / "source_manifest_checked.json").write_text(json.dumps(observed, indent=2) + "\n")

    conn = sqlite3.connect(str(ROOT / "scores.sqlite"), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS scores (seed INTEGER NOT NULL, example_index INTEGER NOT NULL, method TEXT NOT NULL, prompt_sha256 TEXT NOT NULL, reward REAL NOT NULL, formatted_tokens INTEGER NOT NULL, scored_utc TEXT NOT NULL, PRIMARY KEY(seed, example_index, method))")
    protocol_sha = sha_file(ROOT / "protocol.md")
    input_sha = sha_file(ROOT / "input_manifest.json")
    meta = {"model_revision": REVISION, "protocol_sha256": protocol_sha, "input_manifest_sha256": input_sha, "attention_backend": "sdpa", "dtype": "bfloat16", "batch_size": "1"}
    for k, v in meta.items():
        old = conn.execute("SELECT value FROM metadata WHERE key=?", (k,)).fetchone()
        assert old is None or old[0] == v, (k, old, v)
        conn.execute("INSERT OR IGNORE INTO metadata VALUES (?, ?)", (k, v))
    conn.commit()

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL), local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", num_labels=1,
    )
    model.eval()
    assert model.config._attn_implementation == "sdpa"
    max_context = min(int(getattr(model.config, "max_position_embeddings", 16384)), 16384)

    def score(prompt, response):
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=False, add_generation_prompt=False,
        )
        if tokenizer.bos_token and formatted.startswith(tokenizer.bos_token):
            formatted = formatted[len(tokenizer.bos_token):]
        inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=True)
        n = int(inputs["input_ids"].shape[1])
        assert n <= max_context, (n, max_context)
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        with torch.no_grad():
            reward = float(model(**inputs).logits[0, 0].float().item())
        assert math.isfinite(reward)
        return reward, n

    # Score the first two inputs as a quick GPU check before the full pass; the scoring rule is unchanged.
    t0 = time.monotonic()
    smoke = []
    for seed, index, method, prompt_hash, response, prompt in rows[:2]:
        reward, n = score(prompt, response)
        smoke.append({"seed": seed, "example_index": index, "method": method,
                      "prompt_sha256": prompt_hash, "reward": reward, "formatted_tokens": n})
    torch.cuda.synchronize()
    smoke_data = {"examples": smoke, "elapsed_seconds": time.monotonic() - t0,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "device": torch.cuda.get_device_name(0),
                  "model_revision": REVISION}
    (ROOT / "smoke.json").write_text(json.dumps(smoke_data, indent=2) + "\n")
    print("GPU smoke:", json.dumps(smoke_data), flush=True)

    from datetime import datetime, timezone
    completed = set(conn.execute("SELECT seed, example_index, method FROM scores"))
    print(f"Resuming with {len(completed)} scores already committed", flush=True)
    for j, (seed, index, method, prompt_hash, response, prompt) in enumerate(rows):
        key = (seed, index, method)
        if key in completed:
            continue
        reward, n = score(prompt, response)
        with conn:
            conn.execute("INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (seed, index, method, prompt_hash, reward, n, datetime.now(timezone.utc).isoformat()))
        if (j + 1) % 100 == 0:
            print(f"Committed {j + 1}/3520 ordered responses", flush=True)
    count = conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
    assert count == 3520, count
    print(f"COMPLETE {count} scores", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
