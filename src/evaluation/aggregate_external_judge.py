#!/usr/bin/env python3
"""Aggregate independent judge responses for AdaPF-DPO comparisons.

The primary W/L/T counts are computed over individual judge calls. The two
order-swapped calls for one prompt/seed/comparison are used together only as a
bootstrap cluster for uncertainty estimation and as an order-consistency
 diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BOOTSTRAP_SEED = 20260720
DEFAULT_BOOTSTRAP_REPS = 10000
ADAPF_ALIASES = {"adapf", "adapt", "adapf-dpo", "adapt-dpo"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def canonical_id(custom_id: str) -> str:
    cid = custom_id or ""
    # Strip the request-ID prefixes used in the recorded batch files.
    for prefix in ("corr_ahh_", "cor" + "rected_ahh_", "corr_"):
        if cid.startswith(prefix):
            cid = cid[len(prefix):]
    for suffix in ("__retry2", "__retry1"):
        if cid.endswith(suffix):
            cid = cid[: -len(suffix)]
    return cid


def normalize_comparison(value: str, baseline: str) -> str:
    comp = (value or "").strip()
    comp = comp.replace("adapt_vs_", "adapf_vs_")
    if not comp:
        comp = f"adapf_vs_{baseline}"
    return comp


def is_adapf(label: str) -> bool:
    return (label or "").strip().lower() in ADAPF_ALIASES


def extract_output_text(obj: dict[str, Any]) -> str:
    body = obj
    if isinstance(obj.get("response"), dict):
        body = obj["response"].get("body") or obj["response"]
    if isinstance(body.get("body"), dict):
        body = body["body"]
    if isinstance(body.get("output_text"), str):
        return body["output_text"].strip()
    chunks: list[str] = []
    for item in body.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict):
                text = content.get("text") or content.get("output_text")
                if isinstance(text, str):
                    chunks.append(text)
    return "\n".join(chunks).strip()


def response_status(obj: dict[str, Any]) -> tuple[str, str]:
    response = obj.get("response") if isinstance(obj.get("response"), dict) else {}
    status_code = response.get("status_code", "")
    body = response.get("body") if isinstance(response.get("body"), dict) else obj.get("body", {})
    status = body.get("status", "") if isinstance(body, dict) else ""
    return str(status_code), str(status)


def parse_judgment(text: str) -> tuple[str, str]:
    if not text.strip():
        raise ValueError("empty output text")
    match = re.search(r"\{.*\}", text.strip(), flags=re.S)
    raw = match.group(0) if match else text.strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("judge output is not a JSON object")
    winner = str(parsed.get("winner", "")).strip().upper()
    reason = str(parsed.get("brief_reason", "")).strip()
    if winner not in {"A", "B", "TIE"}:
        raise ValueError(f"invalid winner: {winner!r}")
    if not reason:
        raise ValueError("missing brief_reason")
    return winner, reason


def decode_outcome(winner: str, order_a: str, order_b: str) -> tuple[str, float]:
    if winner == "TIE":
        return "adapf_tie", 0.5
    chosen = order_a if winner == "A" else order_b
    if is_adapf(chosen):
        return "adapf_win", 1.0
    return "adapf_loss", 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    vals = sorted(values)
    pos = (len(vals) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def bootstrap_ci(unit_scores: list[tuple[str, float]], reps: int, seed: int) -> tuple[float, float]:
    if not unit_scores:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    scores = [score for _, score in sorted(unit_scores)]
    n = len(scores)
    estimates: list[float] = []
    for _ in range(reps):
        estimates.append(sum(scores[rng.randrange(n)] for _ in range(n)) / n)
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def fmt(value: float) -> str:
    return f"{value:.6f}"


def load_raw_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                rows.append({"custom_id": f"__malformed_line_{line_no}", "__error__": repr(exc)})
    return rows


def build_manifest_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for row in rows:
        cid = row.get("judge_call_id") or row.get("custom_id") or ""
        if cid:
            index[canonical_id(cid)] = row
        raw_hash = row.get("raw_custom_id_sha256") or ""
        if raw_hash:
            index[f"sha256:{raw_hash}"] = row
    return index


def parse_calls(manifest_rows: list[dict[str, str]], raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    index = build_manifest_index(manifest_rows)
    seen: set[str] = set()
    parsed: list[dict[str, Any]] = []
    unusable: list[dict[str, Any]] = []

    for raw in raw_rows:
        raw_id = str(raw.get("custom_id") or raw.get("id") or "")
        row = index.get(canonical_id(raw_id)) or index.get(f"sha256:{sha256_text(raw_id)}")
        if row is None:
            unusable.append({"custom_id": raw_id, "issue": "custom_id_not_in_manifest"})
            continue
        manifest_id = row.get("judge_call_id") or row.get("custom_id") or raw_id
        key = canonical_id(manifest_id)
        if key in seen:
            unusable.append({"custom_id": raw_id, "issue": "duplicate_response"})
            continue
        seen.add(key)
        status_code, status = response_status(raw)
        try:
            if raw.get("__error__"):
                raise ValueError(raw["__error__"])
            winner, reason = parse_judgment(extract_output_text(raw))
            outcome, score = decode_outcome(winner, row.get("order_A", ""), row.get("order_B", ""))
            parse_status = "valid"
            issue = ""
        except Exception as exc:
            winner, reason, outcome, score = "", "", "", ""
            parse_status = "unusable"
            issue = str(exc)
            unusable.append({"custom_id": raw_id, "issue": issue})
        parsed.append({
            "judge_call_id": manifest_id,
            "raw_custom_id": raw_id,
            "statistical_unit_id": row.get("statistical_unit_id", ""),
            "seed": row.get("seed", ""),
            "prompt_index": row.get("prompt_index", row.get("prompt_id", "")),
            "comparison": normalize_comparison(row.get("comparison", ""), row.get("baseline_method", "")),
            "baseline_method": row.get("baseline_method", ""),
            "order": row.get("order", ""),
            "order_A": row.get("order_A", ""),
            "order_B": row.get("order_B", ""),
            "status_code": status_code,
            "response_status": status,
            "parse_status": parse_status,
            "winner": winner,
            "brief_reason_sha256": sha256_text(reason) if reason else "",
            "adapf_outcome": outcome,
            "adapf_score": score,
            "validation_notes": issue,
        })

    expected = {canonical_id(r.get("judge_call_id") or r.get("custom_id") or "") for r in manifest_rows}
    missing = sorted(expected - seen)
    for cid in missing:
        unusable.append({"custom_id": cid, "issue": "missing_response"})
    return parsed, unusable


def build_units(valid_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in valid_calls:
        by_unit[row["statistical_unit_id"]].append(row)
    units: list[dict[str, Any]] = []
    for unit_id, rows in sorted(by_unit.items()):
        wins = sum(1 for r in rows if r["adapf_outcome"] == "adapf_win")
        losses = sum(1 for r in rows if r["adapf_outcome"] == "adapf_loss")
        ties = sum(1 for r in rows if r["adapf_outcome"] == "adapf_tie")
        score = sum(float(r["adapf_score"]) for r in rows) / len(rows)
        if score > 0.5:
            label = "adapf_favored"
        elif score < 0.5:
            label = "baseline_favored"
        else:
            label = "tie_or_split"
        outcomes = sorted(r["adapf_outcome"] for r in rows)
        orders = sorted(r["order"] for r in rows)
        units.append({
            "statistical_unit_id": unit_id,
            "seed": rows[0]["seed"],
            "prompt_index": rows[0]["prompt_index"],
            "comparison": rows[0]["comparison"],
            "baseline_method": rows[0]["baseline_method"],
            "orders_present": "|".join(orders),
            "judgments_in_unit": len(rows),
            "call_level_adapf_wins": wins,
            "call_level_adapf_losses": losses,
            "call_level_ties": ties,
            "unit_mean_score": fmt(score),
            "unit_diagnostic_label": label,
            "order_consistent": len(set(outcomes)) == 1,
            "outcome_pair_pattern": "__".join(outcomes),
        })
    return units


def summarize_calls(valid_calls: list[dict[str, Any]], units: list[dict[str, Any]], reps: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    aggregate_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    comparisons = sorted({r["comparison"] for r in valid_calls})

    def one_summary(scope_calls: list[dict[str, Any]], scope_units: list[dict[str, Any]]) -> dict[str, Any]:
        wins = sum(1 for r in scope_calls if r["adapf_outcome"] == "adapf_win")
        losses = sum(1 for r in scope_calls if r["adapf_outcome"] == "adapf_loss")
        ties = sum(1 for r in scope_calls if r["adapf_outcome"] == "adapf_tie")
        judgments = wins + losses + ties
        rate = (wins + 0.5 * ties) / judgments if judgments else float("nan")
        unit_scores = [(u["statistical_unit_id"], float(u["unit_mean_score"])) for u in scope_units]
        ci_lo, ci_hi = bootstrap_ci(unit_scores, reps, seed)
        labels = Counter(u["unit_diagnostic_label"] for u in scope_units)
        return {
            "prompt_seed_units": len(scope_units),
            "judgments": judgments,
            "adapf_wins": wins,
            "adapf_losses": losses,
            "ties": ties,
            "tie_adjusted_adapf_win_rate": fmt(rate),
            "ci_lower_95": fmt(ci_lo),
            "ci_upper_95": fmt(ci_hi),
            "bootstrap_replicates": reps,
            "bootstrap_seed": seed,
            "bootstrap_unit": "order_swapped_prompt_seed_pair",
            "diagnostic_units_adapf_favored": labels["adapf_favored"],
            "diagnostic_units_baseline_favored": labels["baseline_favored"],
            "diagnostic_units_tie_or_split": labels["tie_or_split"],
        }

    for comp in comparisons:
        calls = [r for r in valid_calls if r["comparison"] == comp]
        comp_units = [u for u in units if u["comparison"] == comp]
        aggregate_rows.append({"comparison": comp, "baseline_method": calls[0]["baseline_method"], **one_summary(calls, comp_units)})
        for seed_value in sorted({r["seed"] for r in calls}, key=lambda x: int(x) if str(x).isdigit() else str(x)):
            scalls = [r for r in calls if r["seed"] == seed_value]
            sunits = [u for u in comp_units if u["seed"] == seed_value]
            seed_rows.append({"comparison": comp, "baseline_method": scalls[0]["baseline_method"], "seed": seed_value, **one_summary(scalls, sunits)})
        patterns = Counter(u["outcome_pair_pattern"] for u in comp_units)
        consistent = sum(1 for u in comp_units if str(u["order_consistent"]) == "True")
        consistency_rows.append({
            "comparison": comp,
            "baseline_method": calls[0]["baseline_method"],
            "prompt_seed_units": len(comp_units),
            "consistent_units": consistent,
            "disagreement_units": len(comp_units) - consistent,
            "consistency_rate": fmt(consistent / len(comp_units) if comp_units else float("nan")),
            "pattern_counts_json": json.dumps(dict(sorted(patterns.items())), sort_keys=True),
        })
    return aggregate_rows, seed_rows, consistency_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-output-jsonl", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()

    manifest_rows = read_csv(args.manifest)
    raw_rows = load_raw_jsonl(args.raw_output_jsonl)
    parsed, unusable = parse_calls(manifest_rows, raw_rows)
    valid_calls = [r for r in parsed if r["parse_status"] == "valid" and r["adapf_outcome"]]
    units = build_units(valid_calls)
    aggregate_rows, seed_rows, consistency_rows = summarize_calls(valid_calls, units, args.bootstrap_reps, args.bootstrap_seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    call_fields = [
        "judge_call_id", "raw_custom_id", "statistical_unit_id", "seed", "prompt_index", "comparison",
        "baseline_method", "order", "order_A", "order_B", "status_code", "response_status",
        "parse_status", "winner", "brief_reason_sha256", "adapf_outcome", "adapf_score", "validation_notes",
    ]
    unit_fields = [
        "statistical_unit_id", "seed", "prompt_index", "comparison", "baseline_method", "orders_present",
        "judgments_in_unit", "call_level_adapf_wins", "call_level_adapf_losses", "call_level_ties",
        "unit_mean_score", "unit_diagnostic_label", "order_consistent", "outcome_pair_pattern",
    ]
    summary_fields = [
        "comparison", "baseline_method", "seed", "prompt_seed_units", "judgments", "adapf_wins",
        "adapf_losses", "ties", "tie_adjusted_adapf_win_rate", "ci_lower_95", "ci_upper_95",
        "bootstrap_replicates", "bootstrap_seed", "bootstrap_unit", "diagnostic_units_adapf_favored",
        "diagnostic_units_baseline_favored", "diagnostic_units_tie_or_split",
    ]
    aggregate_fields = [f for f in summary_fields if f != "seed"]
    consistency_fields = ["comparison", "baseline_method", "prompt_seed_units", "consistent_units", "disagreement_units", "consistency_rate", "pattern_counts_json"]

    write_csv(args.output_dir / "parsed_calls.csv", parsed, call_fields)
    write_csv(args.output_dir / "unit_level_diagnostics.csv", units, unit_fields)
    write_csv(args.output_dir / "seed_level_summary.csv", seed_rows, summary_fields)
    write_csv(args.output_dir / "aggregate_summary.csv", aggregate_rows, aggregate_fields)
    write_csv(args.output_dir / "order_consistency.csv", consistency_rows, consistency_fields)
    write_csv(args.output_dir / "unusable_calls.csv", unusable, ["custom_id", "issue"])

    validation = {
        "status": "PASS" if not unusable else "PARTIAL",
        "manifest_rows": len(manifest_rows),
        "raw_rows": len(raw_rows),
        "usable_judgments": len(valid_calls),
        "unusable_judgments": len(unusable),
        "prompt_seed_units": len(units),
        "comparisons": len(aggregate_rows),
        "bootstrap_replicates": args.bootstrap_reps,
        "bootstrap_seed": args.bootstrap_seed,
    }
    write_json(args.output_dir / "validation_summary.json", validation)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if unusable:
        raise SystemExit(f"{len(unusable)} unusable judge calls")


if __name__ == "__main__":
    main()
