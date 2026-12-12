#!/usr/bin/env python3
"""Save PairRM's two unsymmetrized directional logits for frozen increasing-corruption pairs."""

import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

import torch
from llm_blender import Blender


OUT = Path(os.environ["RAW_OUT"])
ROOT = OUT.parent
ADAPTIVE_INPUTS = Path(os.environ["ADAPTIVE_INPUTS"])
FIXED_INPUTS = Path(os.environ["FIXED_INPUTS"])
MODEL_DIR = ROOT / "pairrm_runtime"
PAIRRM_REV = "5b880cc73776ac75a835b3e0bd5169bcb5be013b"
DEBERTA_REV = "64a8c8eab3e352a784c658aef62be1662607476f"
FIELDS = ["seed", "example_index", "prompt_sha256", "identity_sha256", "adapf_response_sha256", "fixedq_response_sha256", "logit_adapf_first", "logit_fixedq_first"]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode())


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def identity(row):
    return (row["prompt"], row["generation_prompt"], row["chosen"], row["rejected"])


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    assert torch.cuda.is_available(), "Run inference on a GPU compute node"
    assert MODEL_DIR.joinpath("model.safetensors").is_file(), "Pinned cached PairRM model missing"
    OUT.mkdir(parents=True, exist_ok=True)
    blender = Blender()
    blender.loadranker(str(MODEL_DIR), device="cuda")
    assert blender.ranker_config.ranker_type == "pairranker"
    manifest = []
    count = 0
    with (OUT / "raw_directional_logits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seed in range(42, 47):
            apath = ADAPTIVE_INPUTS / f"seed{seed}/test_generations.jsonl"
            bpath = FIXED_INPUTS / f"seed{seed}/test_generations.jsonl"
            a, b = read_jsonl(apath), read_jsonl(bpath)
            aid, bid = list(map(identity, a)), list(map(identity, b))
            assert len(a) == len(b) == len(set(aid)) == len(set(bid)) == 352, seed
            assert aid == bid, f"Identity mismatch for seed {seed}"
            assert all(row.get("pref_mode") == "adapt" for row in a)
            assert all(row.get("pref_mode") == "cm_fixedq" for row in b)
            for arm, path in (("adapf", apath), ("cm_fixedq", bpath)):
                manifest.append({"seed": seed, "arm": arm, "path": str(path), "sha256": sha_bytes(path.read_bytes()), "rows": 352})
            prompts = [str(row["prompt"]) for row in a]
            adapf = [str(row.get("generated", "") or "") for row in a]
            fixedq = [str(row.get("generated", "") or "") for row in b]
            ab = blender.compare(prompts, adapf, fixedq, mode="[A,B]", return_logits=True, batch_size=8, disable_tqdm=True)
            ba = blender.compare(prompts, adapf, fixedq, mode="[B,A]", return_logits=True, batch_size=8, disable_tqdm=True)
            assert len(ab) == len(ba) == 352
            for idx, (x, y) in enumerate(zip(ab, ba)):
                x, y = float(x), float(y)
                assert math.isfinite(x) and math.isfinite(y), (seed, idx, x, y)
                ident = json.dumps(aid[idx], ensure_ascii=False, separators=(",", ":"))
                writer.writerow({
                    "seed": seed, "example_index": idx,
                    "prompt_sha256": sha_text(prompts[idx]),
                    "identity_sha256": sha_text(ident),
                    "adapf_response_sha256": sha_text(adapf[idx]),
                    "fixedq_response_sha256": sha_text(fixedq[idx]),
                    "logit_adapf_first": repr(x),
                    "logit_fixedq_first": repr(y),
                })
                count += 1
            f.flush()
    assert count == 1760
    (OUT / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    runtime = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "pairrm_revision": PAIRRM_REV,
        "deberta_revision": DEBERTA_REV,
        "model_dir": str(MODEL_DIR),
        "ranker_type": blender.ranker_config.ranker_type,
        "llm_blender_version": version("llm-blender"),
        "torch_version": version("torch"),
        "cuda_device": torch.cuda.get_device_name(0),
        "protocol_sha256": sha_bytes((OUT / "protocol.md").read_bytes()),
        "score_script_sha256": sha_bytes(Path(__file__).read_bytes()),
        "pairs": count,
    }
    (OUT / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(f"Saved {count} pairs of raw directional logits")


if __name__ == "__main__":
    main()
