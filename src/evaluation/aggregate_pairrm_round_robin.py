#!/usr/bin/env python3
"""Aggregate pairwise PairRM outcomes into tie-adjusted method scores."""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    os.replace(tmp, path)


def method_scores(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        seed = row.get("seed", "")
        a = row.get("method_a") or row.get("family_a") or row.get("config_a")
        b = row.get("method_b") or row.get("family_b") or row.get("config_b")
        wins_a = float(row.get("wins_a", 0) or 0)
        ties = float(row.get("ties", 0) or 0)
        wins_b = float(row.get("wins_b", row.get("losses_a", 0)) or 0)
        total = wins_a + ties + wins_b
        if not total:
            continue
        score_a = (wins_a + 0.5 * ties) / total
        score_b = (wins_b + 0.5 * ties) / total
        scores[(seed, a)].append(score_a)
        scores[(seed, b)].append(score_b)
    out: list[dict[str, object]] = []
    for (seed, method), values in sorted(scores.items()):
        out.append({"seed": seed, "method": method, "pairrm_round_robin_score": mean(values), "comparisons": len(values)})
    return out


def summarize(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in seed_rows:
        grouped[str(row["method"])].append(float(row["pairrm_round_robin_score"]))
    out: list[dict[str, object]] = []
    for method, values in sorted(grouped.items()):
        out.append({
            "method": method,
            "n_seed_rows": len(values),
            "pairrm_mean": mean(values),
            "pairrm_sample_sd": stdev(values) if len(values) > 1 else 0.0,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise-csv", required=True, type=Path)
    parser.add_argument("--seed-output", required=True, type=Path)
    parser.add_argument("--method-output", required=True, type=Path)
    args = parser.parse_args()
    seed_rows = method_scores(read_csv(args.pairwise_csv))
    write_csv(args.seed_output, seed_rows, ["seed", "method", "pairrm_round_robin_score", "comparisons"])
    write_csv(args.method_output, summarize(seed_rows), ["method", "n_seed_rows", "pairrm_mean", "pairrm_sample_sd"])


if __name__ == "__main__":
    main()
