#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]


def rows(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def close(a: float, b: float, tol: float = 5e-6) -> bool:
    return abs(a - b) <= tol


def sample_sd(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def check_grouped_summary(
    errors: list[str],
    label: str,
    seed_rel: str,
    summary_rel: str,
    group_col: str,
    metrics: list[tuple[str, str, str]],
) -> dict[str, dict[str, dict[str, float]]]:
    seed_rows = rows(seed_rel)
    summary_rows = rows(summary_rel)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in seed_rows:
        grouped[row[group_col]].append(row)
    recomputed: dict[str, dict[str, dict[str, float]]] = {}
    for summary in summary_rows:
        key = summary[group_col]
        source_rows = grouped[key]
        recomputed[key] = {}
        for seed_col, mean_col, sd_col in metrics:
            vals = [as_float(row[seed_col]) for row in source_rows]
            calc_mean = mean(vals)
            calc_sd = sample_sd(vals)
            ref_mean = as_float(summary.get(mean_col))
            ref_sd = as_float(summary.get(sd_col))
            recomputed[key][seed_col] = {"mean": calc_mean, "sample_sd": calc_sd}
            if not close(calc_mean, ref_mean):
                errors.append(f"{label} {key} {mean_col}: {calc_mean} != {ref_mean}")
            if not close(calc_sd, ref_sd):
                errors.append(f"{label} {key} {sd_col}: {calc_sd} != {ref_sd}")
    return recomputed


def pearson(xs: list[float], ys: list[float]) -> float:
    mx = mean(xs)
    my = mean(ys)
    denom = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def ranks(values: list[float]) -> list[float]:
    ordered = sorted((value, index) for index, value in enumerate(values))
    result = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank = (i + 1 + j) / 2
        for _, index in ordered[i:j]:
            result[index] = rank
        i = j
    return result


def main() -> None:
    errors: list[str] = []
    checked: list[str] = []

    hs2 = check_grouped_summary(
        errors,
        "HelpSteer2",
        "results/helpsteer2/seed_level_results.csv",
        "results/helpsteer2/method_summary.csv",
        "method",
        [("urm_mean", "urm_mean_mean", "urm_mean_std"), ("pairrm_mean", "pairrm_mean_mean", "pairrm_mean_std")],
    )
    checked.append("HelpSteer2 URM/PairRM means and sample standard deviations")

    ahh = check_grouped_summary(
        errors,
        "Anthropic HH",
        "results/anthropic_hh/seed_level_metrics.csv",
        "results/anthropic_hh/method_metric_summary.csv",
        "method_family",
        [("urm_mean", "urm_mean", "urm_std_across_seeds"), ("pairrm", "pairrm_mean", "pairrm_std")],
    )
    checked.append("Anthropic HH URM/PairRM means and sample standard deviations")

    selection = check_grouped_summary(
        errors,
        "selection rule ablation",
        "results/selection_rule_ablation/selection_rule_ablation_seed_results.csv",
        "results/selection_rule_ablation/selection_rule_ablation_summary.csv",
        "selection_rule",
        [
            ("urm_mean", "urm_mean_mean", "urm_mean_sample_sd"),
            ("pairrm_mean", "pairrm_mean_mean", "pairrm_mean_sample_sd"),
            ("empty_rate", "empty_rate_mean", "empty_rate_sample_sd"),
            ("very_short_rate", "very_short_rate_mean", "very_short_rate_sample_sd"),
            ("near_cap_rate", "near_cap_rate_mean", "near_cap_rate_sample_sd"),
            ("repeated_ngram_rate", "repeated_ngram_rate_mean", "repeated_ngram_rate_sample_sd"),
        ],
    )
    checked.append("candidate-selection ablation means and sample standard deviations")

    for row in rows("results/count_matched_control/per_seed_results.csv"):
        adapf = int(float(row["adaptive_exclusions"]))
        static = int(float(row["static_exclusions"]))
        if adapf != static:
            errors.append(f"count-matched exclusion mismatch seed {row['seed']}: {adapf} != {static}")
        if int(float(row["exclusion_difference_static_minus_adapf"])) != static - adapf:
            errors.append(f"count-matched difference mismatch seed {row['seed']}")
    checked.append("count-matched exclusion equality")

    cm_rows = rows("results/count_matched_control/per_seed_results.csv")
    cm_summary = {r["metric"]: r for r in rows("results/count_matched_control/three_seed_summary.csv")}
    for metric in ["adapf_urm", "static_urm", "delta_urm_adapf_minus_static", "pairrm_adapf_tie_adjusted_win_rate"]:
        vals = [as_float(r[metric]) for r in cm_rows]
        if metric in cm_summary:
            if not close(mean(vals), as_float(cm_summary[metric]["mean"])):
                errors.append(f"count-matched {metric} mean mismatch")
            if not close(sample_sd(vals), as_float(cm_summary[metric]["sample_sd"])):
                errors.append(f"count-matched {metric} sample_sd mismatch")
    checked.append("count-matched summary means and sample standard deviations")

    pts = rows("results/evaluator_disagreement/adapf27_evaluator_scatter_source.csv")
    if len(pts) != 27:
        errors.append(f"expected 27 AdaPF configurations, found {len(pts)}")
    counts = defaultdict(int)
    xs: list[float] = []
    ys: list[float] = []
    for row in pts:
        x = as_float(row.get("delta_urm") or row.get("delta_urm_vs_vanilla") or row.get("x_delta_urm"))
        y = as_float(row.get("delta_pairrm") or row.get("delta_pairrm_vs_vanilla") or row.get("y_delta_pairrm"))
        xs.append(x)
        ys.append(y)
        if x > 0 and y > 0:
            counts["Both"] += 1
        elif x > 0 and y <= 0:
            counts["URM only"] += 1
        elif x <= 0 and y > 0:
            counts["PairRM only"] += 1
        else:
            counts["Neither"] += 1
    expected_counts = {"Both": 3, "URM only": 11, "PairRM only": 5, "Neither": 8}
    if dict(counts) != expected_counts:
        errors.append(f"quadrant counts {dict(counts)} != {expected_counts}")
    p = pearson(xs, ys)
    s = pearson(ranks(xs), ranks(ys))
    if not close(p, -0.305379, 1e-5):
        errors.append(f"Pearson {p} != -0.305379")
    if not close(s, -0.261294, 1e-5):
        errors.append(f"Spearman {s} != -0.261294")
    checked.append("27-configuration quadrant counts and Pearson/Spearman association")

    payload = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "checked": checked,
        "recomputed": {
            "helpsteer2": hs2,
            "anthropic_hh": ahh,
            "selection_rule_ablation": selection,
            "evaluator_disagreement_counts": dict(counts),
            "evaluator_disagreement_pearson": p,
            "evaluator_disagreement_spearman": s,
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
