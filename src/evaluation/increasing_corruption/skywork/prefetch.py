#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"
REPO = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"

path = snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(ROOT / "model"), max_workers=4)
files = []
for p in sorted(Path(path).rglob("*")):
    if not p.is_file() or ".cache" in p.parts:
        continue
    files.append({"name": str(p.relative_to(path)), "bytes": p.stat().st_size})
total = sum(x["bytes"] for x in files)
assert total > 15_000_000_000, total
assert len(list(Path(path).glob("model-*.safetensors"))) == 4
(ROOT / "model_manifest.json").write_text(json.dumps({"repo": REPO, "revision": REVISION, "total_bytes": total, "files": files}, indent=2) + "\n")
print(f"Cached {len(files)} files, {total} bytes, revision {REVISION}", flush=True)
