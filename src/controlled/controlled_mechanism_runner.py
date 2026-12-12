#!/usr/bin/env python3
"""Manifest-driven controlled-synthetic AdaPF-DPO mechanism runner.

This controlled simulation isolates reference-screened candidate prevalence and
adaptive filtering-count behavior. It does not instantiate an evolving language
model policy or a policy-reference margin trajectory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import socket
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


EXPECTED_SOURCE_SHA256 = ""
SMOKE_LABEL = "SMOKE_TEST_ONLY"
SUPPORTED_SCHEDULES = {"constant", "increasing", "decreasing", "abrupt_shift", "oscillating"}
SUPPORTED_METHODS = {"adapt", "fixedq"}
SUPPORTED_SCALE_PARAMETERIZATION = "standard_deviation"
REQUIRED_MANIFEST_COLUMNS = [
    "run_id",
    "signal_condition",
    "clean_mean",
    "clean_scale",
    "corrupted_mean",
    "corrupted_scale",
    "scale_parameterization",
    "schedule",
    "dataset_size",
    "seed",
    "batch_size",
    "tau",
    "alpha",
    "ema_beta",
    "method",
    "fixed_q",
    "notes",
]

BATCH_FIELDS = [
    "run_id",
    "signal_condition",
    "schedule",
    "dataset_size",
    "seed",
    "batch_index",
    "num_batches",
    "batch_size_realized",
    "normalized_progress",
    "tau",
    "alpha",
    "ema_beta",
    "method",
    "fixed_q",
    "clean_mean",
    "clean_scale",
    "corrupted_mean",
    "corrupted_scale",
    "scale_parameterization",
    "realized_corruption_count",
    "realized_corruption_fraction",
    "low_trust_candidate_count",
    "low_trust_candidate_fraction",
    "ema_low_trust_fraction",
    "dynamic_filter_count",
    "actual_filter_count",
    "corrupted_filtered_count",
    "clean_filtered_count",
    "corrupted_retained_count",
    "clean_retained_count",
    "filtering_precision",
    "corruption_recall",
    "noisy_survival",
    "clean_retention",
    "filtering_precision_valid",
    "corruption_recall_valid",
    "noisy_survival_valid",
    "clean_retention_valid",
    "candidate_tracking_error",
    "corruption_proxy_error",
    "smoke_test_label",
]

SUMMARY_FIELDS = [
    "run_id",
    "signal_condition",
    "schedule",
    "dataset_size",
    "seed",
    "batch_size",
    "tau",
    "alpha",
    "ema_beta",
    "method",
    "fixed_q",
    "num_batches",
    "total_examples",
    "total_corrupted",
    "total_low_trust_candidates",
    "total_filtered",
    "total_corrupted_filtered",
    "total_clean_filtered",
    "total_corrupted_retained",
    "total_clean_retained",
    "mean_realized_corruption_fraction",
    "mean_low_trust_candidate_fraction",
    "mean_ema_low_trust_fraction",
    "mean_dynamic_filter_count",
    "mean_actual_filter_count",
    "mean_filtering_precision",
    "mean_corruption_recall",
    "mean_noisy_survival",
    "mean_clean_retention",
    "valid_filtering_precision_batches",
    "valid_corruption_recall_batches",
    "valid_noisy_survival_batches",
    "valid_clean_retention_batches",
    "mean_candidate_tracking_error",
    "mean_corruption_proxy_error",
    "adaptation_delay_status",
    "adaptation_delay_batches",
    "adaptation_delay_normalized",
    "pre_shift_q_mean",
    "post_shift_q_mean",
    "response_threshold",
    "shift_batch_index",
    "source_runner_sha256",
    "runner_sha256",
    "input_manifest_sha256",
    "execution_timestamp_utc",
    "python_version",
    "hostname",
    "is_smoke_test",
    "smoke_test_label",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_optional_float(value: str) -> float | None:
    value = (value or "").strip()
    return None if value == "" else float(value)


def parse_optional_int(value: str) -> int | None:
    value = (value or "").strip()
    return None if value == "" else int(value)


def noise_target(schedule: str, batch_index: int, num_batches: int) -> float:
    max_batch_id = max(num_batches - 1, 0)
    if schedule == "constant":
        return 0.20
    if schedule == "increasing":
        return 0.05 + (batch_index / max_batch_id) * (0.40 - 0.05) if max_batch_id else 0.05
    if schedule == "decreasing":
        return 0.40 + (batch_index / max_batch_id) * (0.05 - 0.40) if max_batch_id else 0.40
    if schedule == "abrupt_shift":
        return 0.10 if batch_index < num_batches / 2 else 0.40
    if schedule == "oscillating":
        return 0.05 if batch_index % 2 == 0 else 0.35
    raise ValueError(f"Unknown schedule: {schedule}")


def stable_generation_seed(seed: int, dataset_size: int, schedule: str) -> int:
    """Derive a deterministic per-run seed without Python's salted hash()."""
    return seed * 1_000_003 + dataset_size * 101 + sum(ord(c) for c in schedule)


def generate_examples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    rng = random.Random(stable_generation_seed(config["seed"], config["dataset_size"], config["schedule"]))
    num_batches = math.ceil(config["dataset_size"] / config["batch_size"])
    rows: list[dict[str, Any]] = []
    by_batch: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for example_id in range(config["dataset_size"]):
        batch_index = example_id // config["batch_size"]
        target = noise_target(config["schedule"], batch_index, num_batches)
        utility_a = rng.gauss(0.0, 1.0)
        utility_b = rng.gauss(0.0, 1.0)
        true_preferred = "a" if utility_a >= utility_b else "b"
        is_noisy = rng.random() < target
        observed_chosen = ("b" if true_preferred == "a" else "a") if is_noisy else true_preferred
        observed_rejected = "b" if observed_chosen == "a" else "a"
        score_mean = config["corrupted_mean"] if is_noisy else config["clean_mean"]
        score_scale = config["corrupted_scale"] if is_noisy else config["clean_scale"]
        s_ref = rng.gauss(score_mean, score_scale)
        row = {
            "example_id": example_id,
            "batch_index": batch_index,
            "target_epsilon": target,
            "true_utility_a": utility_a,
            "true_utility_b": utility_b,
            "true_preferred": true_preferred,
            "observed_chosen": observed_chosen,
            "observed_rejected": observed_rejected,
            "is_noisy": is_noisy,
            "s_ref": s_ref,
        }
        rows.append(row)
        by_batch[batch_index].append(row)
    return rows, by_batch


def ratio(numerator: int, denominator: int) -> tuple[float | None, bool]:
    if denominator == 0:
        return None, False
    return numerator / denominator, True


def format_value(value: Any) -> Any:
    return "" if value is None else value


def make_batch_rows(config: dict[str, Any], by_batch: dict[int, list[dict[str, Any]]], smoke: bool) -> list[dict[str, Any]]:
    num_batches = len(by_batch)
    epsilon_hat_prev: float | None = None
    out: list[dict[str, Any]] = []
    for batch_index in sorted(by_batch):
        batch_rows = by_batch[batch_index]
        batch_size_realized = len(batch_rows)
        realized_corruption_count = sum(bool(row["is_noisy"]) for row in batch_rows)
        clean_count = batch_size_realized - realized_corruption_count
        low_trust = [row for row in batch_rows if float(row["s_ref"]) <= config["tau"]]
        low_trust.sort(key=lambda row: (float(row["s_ref"]), int(row["example_id"])))
        realized_corruption_fraction = realized_corruption_count / batch_size_realized
        low_trust_fraction = len(low_trust) / batch_size_realized
        if config["method"] == "adapt":
            beta = config["ema_beta"]
            epsilon_hat = low_trust_fraction if epsilon_hat_prev is None else beta * epsilon_hat_prev + (1.0 - beta) * low_trust_fraction
            dynamic_filter_count = math.floor(config["alpha"] * epsilon_hat * config["batch_size"])
            requested_filter_count = dynamic_filter_count
            epsilon_hat_prev = epsilon_hat
        else:
            epsilon_hat = low_trust_fraction
            dynamic_filter_count = ""
            requested_filter_count = config["fixed_q"]

        feasible_count = min(max(int(requested_filter_count), 0), len(low_trust), batch_size_realized)
        filtered_ids = {int(row["example_id"]) for row in low_trust[:feasible_count]}
        filtered = [row for row in batch_rows if int(row["example_id"]) in filtered_ids]
        retained = [row for row in batch_rows if int(row["example_id"]) not in filtered_ids]
        corrupted_filtered_count = sum(bool(row["is_noisy"]) for row in filtered)
        clean_filtered_count = len(filtered) - corrupted_filtered_count
        corrupted_retained_count = sum(bool(row["is_noisy"]) for row in retained)
        clean_retained_count = len(retained) - corrupted_retained_count

        filtering_precision, filtering_precision_valid = ratio(corrupted_filtered_count, len(filtered))
        corruption_recall, corruption_recall_valid = ratio(corrupted_filtered_count, realized_corruption_count)
        noisy_survival, noisy_survival_valid = ratio(corrupted_retained_count, realized_corruption_count)
        clean_retention, clean_retention_valid = ratio(clean_retained_count, clean_count)
        normalized_progress = 0.0 if num_batches <= 1 else batch_index / (num_batches - 1)

        out.append(
            {
                "run_id": config["run_id"],
                "signal_condition": config["signal_condition"],
                "schedule": config["schedule"],
                "dataset_size": config["dataset_size"],
                "seed": config["seed"],
                "batch_index": batch_index,
                "num_batches": num_batches,
                "batch_size_realized": batch_size_realized,
                "normalized_progress": normalized_progress,
                "tau": config["tau"],
                "alpha": config["alpha"] if config["method"] == "adapt" else "",
                "ema_beta": config["ema_beta"] if config["method"] == "adapt" else "",
                "method": config["method"],
                "fixed_q": config["fixed_q"] if config["method"] == "fixedq" else "",
                "clean_mean": config["clean_mean"],
                "clean_scale": config["clean_scale"],
                "corrupted_mean": config["corrupted_mean"],
                "corrupted_scale": config["corrupted_scale"],
                "scale_parameterization": config["scale_parameterization"],
                "realized_corruption_count": realized_corruption_count,
                "realized_corruption_fraction": realized_corruption_fraction,
                "low_trust_candidate_count": len(low_trust),
                "low_trust_candidate_fraction": low_trust_fraction,
                "ema_low_trust_fraction": epsilon_hat,
                "dynamic_filter_count": dynamic_filter_count,
                "actual_filter_count": len(filtered),
                "corrupted_filtered_count": corrupted_filtered_count,
                "clean_filtered_count": clean_filtered_count,
                "corrupted_retained_count": corrupted_retained_count,
                "clean_retained_count": clean_retained_count,
                "filtering_precision": format_value(filtering_precision),
                "corruption_recall": format_value(corruption_recall),
                "noisy_survival": format_value(noisy_survival),
                "clean_retention": format_value(clean_retention),
                "filtering_precision_valid": filtering_precision_valid,
                "corruption_recall_valid": corruption_recall_valid,
                "noisy_survival_valid": noisy_survival_valid,
                "clean_retention_valid": clean_retention_valid,
                "candidate_tracking_error": abs(epsilon_hat - low_trust_fraction),
                "corruption_proxy_error": abs(epsilon_hat - realized_corruption_fraction),
                "smoke_test_label": SMOKE_LABEL if smoke else "",
            }
        )
    return out


def numeric_values(rows: list[dict[str, Any]], field: str, valid_field: str | None = None) -> list[float]:
    values = []
    for row in rows:
        if valid_field is not None and str(row[valid_field]) != "True":
            continue
        value = row[field]
        if value == "" or value is None:
            continue
        values.append(float(value))
    return values


def avg(values: list[float]) -> float | None:
    return None if not values else sum(values) / len(values)


def adaptation_delay(batch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch_rows or batch_rows[0]["method"] != "adapt" or batch_rows[0]["schedule"] != "abrupt_shift":
        return {
            "adaptation_delay_status": "not_defined",
            "adaptation_delay_batches": "",
            "adaptation_delay_normalized": "",
            "pre_shift_q_mean": "",
            "post_shift_q_mean": "",
            "response_threshold": "",
            "shift_batch_index": "",
        }
    num_batches = int(batch_rows[0]["num_batches"])
    shift = next(i for i in range(num_batches) if i >= num_batches / 2)
    pre = [float(row["dynamic_filter_count"]) for row in batch_rows if int(row["batch_index"]) < shift]
    post = [float(row["dynamic_filter_count"]) for row in batch_rows if int(row["batch_index"]) >= shift]
    pre_window = max(1, math.ceil(len(pre) * 0.20))
    post_window = max(1, math.ceil(len(post) * 0.20))
    pre_mean = mean(pre[-pre_window:]) if pre else float("nan")
    post_mean = mean(post[-post_window:]) if post else float("nan")
    delta = post_mean - pre_mean
    threshold = pre_mean + 0.9 * delta
    base = {
        "pre_shift_q_mean": pre_mean,
        "post_shift_q_mean": post_mean,
        "response_threshold": threshold,
        "shift_batch_index": shift,
    }
    if abs(delta) < 1.0:
        return {
            "adaptation_delay_status": "not_identifiable",
            "adaptation_delay_batches": "",
            "adaptation_delay_normalized": "",
            **base,
        }
    shifted_rows = [row for row in batch_rows if int(row["batch_index"]) >= shift]
    for offset in range(0, max(0, len(shifted_rows) - 2)):
        window = shifted_rows[offset : offset + 3]
        q_values = [float(row["dynamic_filter_count"]) for row in window]
        reached = all(q >= threshold for q in q_values) if delta > 0 else all(q <= threshold for q in q_values)
        if reached:
            return {
                "adaptation_delay_status": "reached",
                "adaptation_delay_batches": offset,
                "adaptation_delay_normalized": offset / len(shifted_rows) if shifted_rows else "",
                **base,
            }
    return {
        "adaptation_delay_status": "not_reached",
        "adaptation_delay_batches": "",
        "adaptation_delay_normalized": "",
        **base,
    }


def summarize_run(
    config: dict[str, Any],
    batch_rows: list[dict[str, Any]],
    manifest_sha: str,
    source_sha: str,
    patched_sha: str,
    timestamp: str,
    smoke: bool,
) -> dict[str, Any]:
    delay = adaptation_delay(batch_rows)
    summary = {
        "run_id": config["run_id"],
        "signal_condition": config["signal_condition"],
        "schedule": config["schedule"],
        "dataset_size": config["dataset_size"],
        "seed": config["seed"],
        "batch_size": config["batch_size"],
        "tau": config["tau"],
        "alpha": config["alpha"] if config["method"] == "adapt" else "",
        "ema_beta": config["ema_beta"] if config["method"] == "adapt" else "",
        "method": config["method"],
        "fixed_q": config["fixed_q"] if config["method"] == "fixedq" else "",
        "num_batches": len(batch_rows),
        "total_examples": sum(int(row["batch_size_realized"]) for row in batch_rows),
        "total_corrupted": sum(int(row["realized_corruption_count"]) for row in batch_rows),
        "total_low_trust_candidates": sum(int(row["low_trust_candidate_count"]) for row in batch_rows),
        "total_filtered": sum(int(row["actual_filter_count"]) for row in batch_rows),
        "total_corrupted_filtered": sum(int(row["corrupted_filtered_count"]) for row in batch_rows),
        "total_clean_filtered": sum(int(row["clean_filtered_count"]) for row in batch_rows),
        "total_corrupted_retained": sum(int(row["corrupted_retained_count"]) for row in batch_rows),
        "total_clean_retained": sum(int(row["clean_retained_count"]) for row in batch_rows),
        "mean_realized_corruption_fraction": avg(numeric_values(batch_rows, "realized_corruption_fraction")),
        "mean_low_trust_candidate_fraction": avg(numeric_values(batch_rows, "low_trust_candidate_fraction")),
        "mean_ema_low_trust_fraction": avg(numeric_values(batch_rows, "ema_low_trust_fraction")),
        "mean_dynamic_filter_count": avg(numeric_values(batch_rows, "dynamic_filter_count")) if config["method"] == "adapt" else "",
        "mean_actual_filter_count": avg(numeric_values(batch_rows, "actual_filter_count")),
        "mean_filtering_precision": avg(numeric_values(batch_rows, "filtering_precision", "filtering_precision_valid")),
        "mean_corruption_recall": avg(numeric_values(batch_rows, "corruption_recall", "corruption_recall_valid")),
        "mean_noisy_survival": avg(numeric_values(batch_rows, "noisy_survival", "noisy_survival_valid")),
        "mean_clean_retention": avg(numeric_values(batch_rows, "clean_retention", "clean_retention_valid")),
        "valid_filtering_precision_batches": sum(str(row["filtering_precision_valid"]) == "True" for row in batch_rows),
        "valid_corruption_recall_batches": sum(str(row["corruption_recall_valid"]) == "True" for row in batch_rows),
        "valid_noisy_survival_batches": sum(str(row["noisy_survival_valid"]) == "True" for row in batch_rows),
        "valid_clean_retention_batches": sum(str(row["clean_retention_valid"]) == "True" for row in batch_rows),
        "mean_candidate_tracking_error": avg(numeric_values(batch_rows, "candidate_tracking_error")),
        "mean_corruption_proxy_error": avg(numeric_values(batch_rows, "corruption_proxy_error")),
        **delay,
        "source_runner_sha256": source_sha,
        "runner_sha256": patched_sha,
        "input_manifest_sha256": manifest_sha,
        "execution_timestamp_utc": timestamp,
        "python_version": sys.version.replace("\n", " "),
        "hostname": socket.gethostname(),
        "is_smoke_test": smoke,
        "smoke_test_label": SMOKE_LABEL if smoke else "",
    }
    return {k: format_value(v) for k, v in summary.items()}


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames or []


def normalize_row(row: dict[str, str]) -> dict[str, Any]:
    method = row["method"].strip()
    return {
        **row,
        "clean_mean": float(row["clean_mean"]),
        "clean_scale": float(row["clean_scale"]),
        "corrupted_mean": float(row["corrupted_mean"]),
        "corrupted_scale": float(row["corrupted_scale"]),
        "dataset_size": int(row["dataset_size"]),
        "seed": int(row["seed"]),
        "batch_size": int(row["batch_size"]),
        "tau": float(row["tau"]),
        "alpha": parse_optional_float(row["alpha"]),
        "ema_beta": parse_optional_float(row["ema_beta"]),
        "fixed_q": parse_optional_int(row["fixed_q"]),
        "method": method,
    }


def executable_condition_key(config: dict[str, Any]) -> tuple[Any, ...]:
    return (
        config["signal_condition"],
        config["clean_mean"],
        config["clean_scale"],
        config["corrupted_mean"],
        config["corrupted_scale"],
        config["scale_parameterization"],
        config["schedule"],
        config["dataset_size"],
        config["seed"],
        config["batch_size"],
        config["tau"],
        config["alpha"] if config["method"] == "adapt" else "",
        config["ema_beta"] if config["method"] == "adapt" else "",
        config["method"],
        config["fixed_q"] if config["method"] == "fixedq" else "",
    )


def validate_manifest(path: Path, output_dir: Path | None = None, selected_run_id: str | None = None, max_runs: int | None = None) -> list[dict[str, Any]]:
    rows, fieldnames = read_manifest(path)
    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in fieldnames]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if not rows:
        raise ValueError("Manifest has no data rows")
    run_ids = [row["run_id"].strip() for row in rows]
    duplicate_run_ids = sorted({run_id for run_id in run_ids if run_ids.count(run_id) > 1})
    if duplicate_run_ids:
        raise ValueError(f"Duplicate run IDs rejected: {duplicate_run_ids}")

    configs = []
    for row in rows:
        if selected_run_id and row["run_id"].strip() != selected_run_id:
            continue
        config = normalize_row(row)
        if config["schedule"] not in SUPPORTED_SCHEDULES:
            raise ValueError(f"Unknown schedule rejected for run {config['run_id']}: {config['schedule']}")
        if config["method"] not in SUPPORTED_METHODS:
            raise ValueError(f"Unknown method rejected for run {config['run_id']}: {config['method']}")
        if config["scale_parameterization"] != SUPPORTED_SCALE_PARAMETERIZATION:
            raise ValueError(
                f"Unsupported scale parameterization rejected for run {config['run_id']}: {config['scale_parameterization']}"
            )
        if config["clean_scale"] <= 0 or config["corrupted_scale"] <= 0:
            raise ValueError(f"Invalid standard deviation rejected for run {config['run_id']}")
        if config["batch_size"] <= 0:
            raise ValueError(f"Invalid batch size rejected for run {config['run_id']}: {config['batch_size']}")
        if config["dataset_size"] <= 0:
            raise ValueError(f"Invalid dataset size rejected for run {config['run_id']}: {config['dataset_size']}")
        if config["method"] == "fixedq":
            if config["fixed_q"] is None:
                raise ValueError(f"Fixed-q row without fixed_q rejected for run {config['run_id']}")
            if config["fixed_q"] < 0:
                raise ValueError(f"Negative fixed_q rejected for run {config['run_id']}")
        if config["method"] == "adapt":
            if config["fixed_q"] is not None:
                raise ValueError(f"AdaPF row with fixed_q value rejected for run {config['run_id']}")
            if config["alpha"] is None or config["ema_beta"] is None:
                raise ValueError(f"AdaPF row missing alpha or ema_beta rejected for run {config['run_id']}")
            if config["alpha"] < 0 or not (0 <= config["ema_beta"] <= 1):
                raise ValueError(f"Invalid AdaPF alpha/ema_beta rejected for run {config['run_id']}")
        configs.append(config)
    if max_runs is not None:
        configs = configs[:max_runs]
    if not configs:
        raise ValueError("No manifest rows selected for execution")

    keys = [executable_condition_key(config) for config in configs]
    duplicate_conditions = sorted({key for key in keys if keys.count(key) > 1})
    if duplicate_conditions:
        raise ValueError(f"Duplicate executable conditions rejected: {duplicate_conditions[:3]}")
    if output_dir is not None:
        collisions = [str(output_dir / "outputs" / config["run_id"]) for config in configs if (output_dir / "outputs" / config["run_id"]).exists()]
        if collisions:
            raise ValueError(f"Output directory collisions rejected: {collisions[:5]}")
    return configs


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def write_outputs(
    configs: list[dict[str, Any]],
    manifest_path: Path,
    output_dir: Path,
    source_runner: Path,
    smoke: bool,
) -> dict[str, Any]:
    patched_sha = sha256(Path(__file__).resolve())
    source_sha = sha256(source_runner)
    if EXPECTED_SOURCE_SHA256 and source_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"Source runner hash mismatch: {source_sha}")
    manifest_sha = sha256(manifest_path)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    all_batches: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for config in configs:
        examples, by_batch = generate_examples(config)
        batch_rows = make_batch_rows(config, by_batch, smoke)
        summary = summarize_run(config, batch_rows, manifest_sha, source_sha, patched_sha, timestamp, smoke)
        run_dir = output_dir / "outputs" / config["run_id"]
        run_dir.mkdir(parents=True, exist_ok=False)
        write_csv(run_dir / "batch_metrics.csv", BATCH_FIELDS, batch_rows)
        metadata = {
            "run_id": config["run_id"],
            "config": config,
            "num_examples": len(examples),
            "num_batches": len(batch_rows),
            "stable_generation_seed": stable_generation_seed(config["seed"], config["dataset_size"], config["schedule"]),
            "seed_derivation": "seed * 1_000_003 + dataset_size * 101 + sum(ord(c) for schedule)",
            "source_runner_sha256": source_sha,
            "runner_sha256": patched_sha,
            "input_manifest_sha256": manifest_sha,
            "execution_timestamp_utc": timestamp,
            "python_version": sys.version.replace("\n", " "),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "is_smoke_test": smoke,
            "smoke_test_label": SMOKE_LABEL if smoke else "",
            }
        write_json(run_dir / "run_metadata.json", metadata)
        write_json(run_dir / "run_summary.json", summary)
        all_batches.extend(batch_rows)
        summaries.append(summary)

    write_csv(output_dir / "all_batch_metrics.csv", BATCH_FIELDS, all_batches)
    write_csv(output_dir / "all_run_summaries.csv", SUMMARY_FIELDS, summaries)
    resolved_rows = []
    for config in configs:
        resolved = dict(config)
        resolved["source_runner_sha256"] = source_sha
        resolved["runner_sha256"] = patched_sha
        resolved["input_manifest_sha256"] = manifest_sha
        resolved["is_smoke_test"] = smoke
        resolved["smoke_test_label"] = SMOKE_LABEL if smoke else ""
        resolved_rows.append(resolved)
    resolved_fields = list(configs[0].keys()) + [
        "source_runner_sha256",
        "runner_sha256",
        "input_manifest_sha256",
        "is_smoke_test",
        "smoke_test_label",
    ]
    write_csv(output_dir / "execution_manifest_resolved.csv", resolved_fields, resolved_rows)
    return {
        "output_dir": str(output_dir),
        "runs_executed": len(configs),
        "batch_rows": len(all_batches),
        "summaries": len(summaries),
        "source_runner_sha256": source_sha,
        "runner_sha256": patched_sha,
        "input_manifest_sha256": manifest_sha,
        "is_smoke_test": smoke,
        "smoke_test_label": SMOKE_LABEL if smoke else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-runner", type=Path, default=Path(__file__).resolve().parent / "controlled_mechanism_runner.py")
    parser.add_argument("--run-id")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.max_runs is not None and args.max_runs <= 0:
        raise SystemExit("--max-runs must be positive")
    if not args.manifest.exists():
        raise SystemExit(f"Manifest not found: {args.manifest}")
    if not args.source_runner.exists():
        raise SystemExit(f"Source runner snapshot not found: {args.source_runner}")

    output_dir = args.output_dir
    if not args.validate_only and output_dir is None:
        raise SystemExit("--output-dir is required unless --validate-only is used")
    configs = validate_manifest(args.manifest, output_dir=output_dir if not args.validate_only else None, selected_run_id=args.run_id, max_runs=args.max_runs)
    if args.validate_only:
        print(f"manifest_valid=true")
        print(f"rows_selected={len(configs)}")
        print(f"source_runner_sha256={sha256(args.source_runner)}")
        return
    start = time.time()
    result = write_outputs(configs, args.manifest, output_dir, args.source_runner, args.smoke_test)
    result["wall_clock_seconds"] = round(time.time() - start, 6)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
