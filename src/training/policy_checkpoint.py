"""Content-verified DPO adapters on their original SFT backbones."""

import hashlib
import json
from pathlib import Path
import re
import tempfile

import torch
from peft import PeftModel, get_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BUNDLE = "policy_bundle"
FORMAT = "adapf.unmerged-policy.v1"


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Missing or invalid checkpoint metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def file_inventory(directory):
    return {p.relative_to(directory).as_posix(): file_digest(p)
            for p in sorted(directory.rglob("*")) if p.is_file()}


def weight_identity(directory, adapter=False):
    directory = Path(directory)
    config = "adapter_config.json" if adapter else "config.json"
    read_json(directory / config)
    if ((directory / BUNDLE).exists() or (directory / "is_lora_checkpoint.txt").exists()
            or (directory / ("config.json" if adapter else "adapter_config.json")).exists()):
        raise ValueError(f"Ambiguous checkpoint or DPO adapter used as a backbone: {directory}")
    stems = ("adapter_model.safetensors", "adapter_model.bin") if adapter else (
        "model.safetensors", "model.safetensors.index.json",
        "pytorch_model.bin", "pytorch_model.bin.index.json")
    weight = next((name for name in stems if (directory / name).is_file()), None)
    if weight is None:
        raise ValueError(f"No supported checkpoint weights in {directory}")
    names = {config, weight}
    if weight.endswith(".index.json"):
        mapping = read_json(directory / weight).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Empty or invalid shard index: {directory / weight}")
        for name in mapping.values():
            if not isinstance(name, str) or Path(name).name != name or not (directory / name).is_file():
                raise ValueError(f"Missing or invalid weight shard {name!r} in {directory}")
            names.add(name)
    if not adapter and (directory / "generation_config.json").is_file():
        names.add("generation_config.json")
    return {"kind": "lora" if adapter else "model",
            "files": {name: file_digest(directory / name) for name in sorted(names)}}


def base_identity(base_model, expected=None):
    base_path = Path(base_model)
    if expected is not None:
        if not isinstance(expected, dict) or expected.get("kind") not in ("model", "hub"):
            raise ValueError("Invalid base model identity in checkpoint manifest")
        if expected["kind"] == "model" and not base_path.is_dir():
            raise ValueError("The checkpoint requires its original local base model files")
        if expected["kind"] == "hub" and str(base_model) != expected.get("repo"):
            raise ValueError("Checkpoint base model identifier mismatch")
    if base_path.is_dir():
        return weight_identity(base_path)
    if base_path.is_absolute() or str(base_model).startswith("."):
        raise ValueError(f"Missing local base model: {base_path}")
    pinned = expected.get("revision") if expected else None
    config = AutoConfig.from_pretrained(base_model, revision=pinned)
    revision = getattr(config, "_commit_hash", None)
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(f"Unable to resolve an immutable base model revision for {base_model}")
    return {"kind": "hub", "repo": str(base_model), "revision": revision}


def record_sft(directory, base, tokenizer):
    root = Path(directory)
    write_json(root / "sft_provenance.json", {
        "format": "adapf.sft.v1", "base": base, "sft": weight_identity(root),
        "tokenizer_codec": tokenizer_identity(tokenizer, codec_only=True),
    })


def source_identity(base_model, sft_dir, dtype, expected=None, allow_unverified_base=False):
    """Bind local weight bytes or a Hub commit, and the full SFT checkpoint.

    An SFT LoRA whose recorded base cannot be matched to ``base_model`` is rejected
    unless ``allow_unverified_base`` is set; the identity then records
    ``sft_base_verified: False``.
    """
    base_path = Path(base_model)
    receipt = Path(sft_dir) / "sft_provenance.json"
    recorded = read_json(receipt) if receipt.exists() else {}
    base = base_identity(base_model, (expected or recorded).get("base"))
    sft = Path(sft_dir)
    adapter = (sft / "adapter_config.json").is_file()
    identity = {"base": base, "sft": weight_identity(sft, adapter), "dtype": str(dtype)}
    if receipt.exists():
        if (recorded.get("format") != "adapf.sft.v1" or recorded.get("base") != base
                or recorded.get("sft") != identity["sft"]):
            raise ValueError("SFT provenance does not match the supplied base or checkpoint files")
        codec = recorded.get("tokenizer_codec")
        if not isinstance(codec, str) or not re.fullmatch("[0-9a-f]{64}", codec):
            raise ValueError("Invalid tokenizer identity in SFT provenance")
        identity["tokenizer_codec"] = codec
    elif (sft / "tokenizer.json").is_file():
        sft_tokenizer = AutoTokenizer.from_pretrained(str(sft), use_fast=True, local_files_only=True)
        if sft_tokenizer.pad_token is None:
            sft_tokenizer.pad_token = sft_tokenizer.eos_token
        identity["tokenizer_codec"] = tokenizer_identity(sft_tokenizer, codec_only=True)
    if expected is not None:
        if adapter and expected.get("sft_base_verified") is False:
            # Fixed by the hashed adapter_config.json; the base itself was never verified.
            identity["sft_base_verified"] = False
        if identity.keys() != expected.keys():
            raise ValueError("Checkpoint SFT provenance fields differ")
        for key in identity:
            if identity[key] != expected.get(key):
                raise ValueError(f"Checkpoint {key} identity mismatch")
    elif adapter:
        metadata = read_json(sft / "adapter_config.json")
        declared = metadata.get("base_model_name_or_path")
        if not declared or metadata.get("peft_type") != "LORA":
            raise ValueError("SFT LoRA must identify the pretrained base used to train it")
        if str(declared) != str(base_model):
            original = Path(declared)
            if not (original.is_dir() and base_path.is_dir()
                    and (original.resolve() == base_path.resolve() or weight_identity(original) == base)):
                if not allow_unverified_base:
                    raise ValueError(
                        "SFT adapter declares a different pretrained base. If the supplied base is the "
                        "model the adapter was trained on, pass --sft_base_unverified to proceed "
                        "without verification.")
                print("[WARN] SFT adapter base could not be verified against the supplied base model",
                      flush=True)
                identity["sft_base_verified"] = False
        if base["kind"] == "hub" and metadata.get("revision") not in (None, base["revision"]):
            raise ValueError("SFT adapter declares a different base revision")
    else:
        base_config = read_json(base_path / "config.json") if base_path.is_dir() else AutoConfig.from_pretrained(
            base_model, revision=base["revision"]).to_dict()
        sft_config = read_json(sft / "config.json")
        for field in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size"):
            if sft_config.get(field) != base_config.get(field):
                raise ValueError(f"SFT and base architectures differ in {field}")
        if base["kind"] == "model":
            def weights(src):
                return {k: v for k, v in src["files"].items() if not k.endswith(".json")}
            if weights(base) == weights(identity["sft"]):
                raise ValueError("The specified SFT checkpoint contains the raw base model weights")
    return identity


def load_full_model(location, dtype, **kwargs):
    model, info = AutoModelForCausalLM.from_pretrained(
        str(location), torch_dtype=dtype, low_cpu_mem_usage=True, output_loading_info=True, **kwargs)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete or incompatible model at {location}: {key}={info[key][:3]}")
    return model


def attach_adapter(backbone, directory):
    model = PeftModel.from_pretrained(backbone, str(directory), is_trainable=False)
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    actual = load_peft_weights(str(directory), device="cpu")
    if actual.keys() != expected.keys():
        # PEFT can also save resized input/output embedding tensors.
        expected = get_peft_model_state_dict(model, save_embedding_layers=True)
    if actual.keys() != expected.keys() or any(v.shape != actual[k].shape for k, v in expected.items()):
        raise ValueError(f"Incomplete or incompatible LoRA tensors in {directory}")
    return model


def load_sft_backbone(cfg, sft_ckpt, dtype, *, sources=None):
    if sources is None:
        sources = source_identity(cfg.base_model, sft_ckpt, dtype,
                                  allow_unverified_base=getattr(cfg, "sft_base_unverified", False))
    if sources["sft"]["kind"] == "lora":
        base = load_full_model(cfg.base_model, dtype, revision=sources["base"].get("revision"))
        model = attach_adapter(base, sft_ckpt).merge_and_unload()
        if hasattr(model, "peft_config"):
            del model.peft_config
    else:
        model = load_full_model(sft_ckpt, dtype)
    model.config.use_cache = False
    model._preference_sources = sources
    return model


def tokenizer_identity(tokenizer, *, codec_only=False):
    if not tokenizer.is_fast:
        raise ValueError("Policy checkpoints require a fast tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # Batch-specific padding and truncation are set afresh on each tokenizer call.
    backend.pop("padding", None)
    backend.pop("truncation", None)
    value = [type(tokenizer).__name__, backend, tokenizer.special_tokens_map]
    if not codec_only:
        value.extend([tokenizer.padding_side, tokenizer.truncation_side, tokenizer.chat_template,
                      tokenizer.model_max_length, tokenizer.clean_up_tokenization_spaces])
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_adapter_state(policy):
    if (not isinstance(policy, PeftModel) or policy.active_adapters != ["default"]
            or set(policy.peft_config) != {"default"}
            or any(getattr(m, "merged", False) for m in policy.modules())):
        raise ValueError("Expected one active, unmerged default DPO adapter")


def run_identity(cfg, mode=None):
    identity = {"seed": cfg.seed, "mode": mode or cfg.pref_mode, "dataset": cfg.dataset_name}
    mode = identity["mode"]
    if mode in ("adapt", "gated_flat"):
        for field in ("adapt_tau", "adapt_alpha", "adapt_ema_beta", "adapt_eps_hat_init"):
            identity[field] = getattr(cfg, field)
    if mode in ("fixedq", "rappo"):
        identity["fixed_q"] = cfg.fixed_q
    if mode in ("rappo", "count_matched_static"):
        identity["adapt_tau"] = cfg.adapt_tau
    if hasattr(cfg, "selection_rule"):
        identity["selection_rule"] = cfg.selection_rule
    return identity


def check_destination(directory):
    root = Path(directory)
    markers = (BUNDLE, "config.json", "adapter_config.json", "is_lora_checkpoint.txt",
               "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin",
               "pytorch_model.bin.index.json", "adapter_model.safetensors", "adapter_model.bin")
    if any((root / name).exists() for name in markers):
        raise FileExistsError(f"Checkpoint destination already contains a policy: {root}")
    return root


def verify_sft_tokenizer(sources, tokenizer):
    if "tokenizer_codec" in sources and sources["tokenizer_codec"] != tokenizer_identity(tokenizer, codec_only=True):
        raise ValueError("Training tokenizer vocabulary or special tokens differ from the SFT tokenizer")


def save_policy(policy, tokenizer, directory, cfg, *, mode=None):
    check_adapter_state(policy)
    sources = getattr(policy.get_base_model(), "_preference_sources", None)
    if not sources:
        raise ValueError("The policy lacks verified SFT initialization")
    verify_sft_tokenizer(sources, tokenizer)
    root = check_destination(directory)
    root.mkdir(parents=True, exist_ok=True)
    # Stage on the same filesystem. Readers can see only a completely published bundle.
    with tempfile.TemporaryDirectory(dir=root, prefix=".policy-") as staging:
        bundle = Path(staging) / BUNDLE
        adapter, tokens = bundle / "adapter", bundle / "tokenizer"
        policy.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
        config = read_json(adapter / "adapter_config.json")
        # An auto-loader cannot reconstruct the SFT backbone from a raw model name.
        config.update(base_model_name_or_path=None, revision=None)
        write_json(adapter / "adapter_config.json", config)
        (adapter / "README.md").unlink(missing_ok=True)
        tokenizer.save_pretrained(str(tokens))
        config = read_json(tokens / "tokenizer_config.json")
        config.update(padding_side=tokenizer.padding_side, truncation_side=tokenizer.truncation_side)
        config.pop("name_or_path", None)
        write_json(tokens / "tokenizer_config.json", config)
        round_trip = AutoTokenizer.from_pretrained(str(tokens), use_fast=True, local_files_only=True)
        token_id = tokenizer_identity(tokenizer)
        if tokenizer_identity(round_trip) != token_id:
            raise ValueError("Saved tokenizer does not reproduce the training tokenizer")
        write_json(bundle / "manifest.json", {
            "format": FORMAT, "sources": sources, "training": run_identity(cfg, mode),
            "generation": {key: getattr(cfg, key) for key in (
                "seed", "do_sample", "temperature", "top_k", "max_prompt_length", "max_new_tokens")},
            "adapter": file_inventory(adapter),
            "tokenizer": file_inventory(tokens), "tokenizer_identity": token_id,
        })
        bundle.rename(root / BUNDLE)


def policy_manifest(directory, cfg):
    bundle = Path(directory) / BUNDLE
    manifest = read_json(bundle / "manifest.json")
    if manifest.get("format") != FORMAT or not isinstance(manifest.get("sources"), dict):
        raise ValueError(f"Unsupported policy checkpoint at {directory}")
    if manifest.get("training") != run_identity(cfg):
        raise ValueError("Checkpoint training identity mismatch (dataset, seed, filtering mode or settings)")
    return manifest


def load_policy(directory, cfg, sft_dir, dtype, device, *, tokenizer=None):
    bundle = Path(directory) / BUNDLE
    manifest = policy_manifest(directory, cfg)
    for name in ("adapter", "tokenizer"):
        files = file_inventory(bundle / name)
        if not files or files != manifest.get(name):
            raise ValueError(f"Checkpoint {name} file identity mismatch")
    if not {"adapter_config.json", "adapter_model.safetensors"} <= manifest["adapter"].keys():
        raise ValueError("The saved policy is missing required LoRA artifacts")
    saved = AutoTokenizer.from_pretrained(str(bundle / "tokenizer"), use_fast=True, local_files_only=True)
    if (tokenizer_identity(saved) != manifest.get("tokenizer_identity") or
            (tokenizer is not None and tokenizer_identity(tokenizer) != tokenizer_identity(saved))):
        raise ValueError("Checkpoint tokenizer identity mismatch")
    sources = source_identity(cfg.base_model, sft_dir, dtype, expected=manifest["sources"])
    backbone = load_sft_backbone(cfg, sft_dir, dtype, sources=sources)
    model = attach_adapter(backbone, bundle / "adapter")
    check_adapter_state(model)
    return model.to(device).eval(), saved
