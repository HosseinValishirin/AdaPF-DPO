#!/usr/bin/env python3
"""Build a gate-preserving flat count schedule with the same total as AdaPF.

Input CSV required columns:
  seed,step,capacity,ada_count

'capacity' is the number of reference-gated candidates |U_t| at this
optimizer step. 'ada_count' is AdaPF's *actual* clipped/floored count.
Inputs are the recorded per-step logs of the adaptive run.

No learning, policy evaluation, or GPU execution is performed.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def flat_schedule(capacities, total, shuffle_seed):
    """Return near-flat integer quotas with cap constraints and exact total."""
    if any(not isinstance(c, int) or c < 0 for c in capacities):
        raise ValueError("All capacities must be nonnegative integers")
    if total < 0 or total > sum(capacities):
        raise ValueError("Target exclusions are impossible under the caps")
    if not capacities:
        if total:
            raise ValueError("Positive target with no steps")
        return []

    left, right = 0, max(capacities)
    while left < right:
        k = (left + right + 1) // 2
        if sum(min(k, cap) for cap in capacities) <= total:
            left = k
        else:
            right = k - 1
    level = left
    counts = [min(level, cap) for cap in capacities]
    remaining = total - sum(counts)
    eligible = [i for i, cap in enumerate(capacities) if cap > counts[i]]
    random.Random(shuffle_seed).shuffle(eligible)
    if not 0 <= remaining <= len(eligible):
        raise AssertionError("Internal waterfilling remainder error")
    for i in eligible[:remaining]:
        counts[i] += 1
    if sum(counts) != total or any(q > c for q, c in zip(counts, capacities)):
        raise AssertionError("Output violates matched-budget or capacity invariant")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tie-seed", type=int, default=20261028,
                    help="Predeclared deterministic tie-break seed")
    args = ap.parse_args()
    with args.input.open(newline="") as fh:
        rdr = csv.DictReader(fh)
        req = {"seed", "step", "capacity", "ada_count"}
        if not rdr.fieldnames or not req.issubset(rdr.fieldnames):
            raise ValueError(f"Input must contain columns {sorted(req)}")
        rows = []
        for line, raw in enumerate(rdr, 2):
            try:
                seed, step = int(raw["seed"]), int(raw["step"])
                cap, qa = int(raw["capacity"]), int(raw["ada_count"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"Bad integers at line {line}") from e
            if min(step, cap, qa) < 0 or qa > cap:
                raise ValueError(f"Invalid step/capacity/count at line {line}")
            rows.append({"seed": seed, "step": step, "capacity": cap,
                         "ada_count": qa})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["seed"]].append(row)
    output = []
    for seed, group in sorted(grouped.items()):
        group.sort(key=lambda x: x["step"])
        steps = [x["step"] for x in group]
        if len(steps) != len(set(steps)):
            raise ValueError(f"Duplicate step within seed {seed}")
        if steps != list(range(len(steps))):
            raise ValueError(f"Seed {seed} steps must be 0..N-1 without gaps")
        caps = [x["capacity"] for x in group]
        qada = [x["ada_count"] for x in group]
        qflat = flat_schedule(caps, sum(qada), args.tie_seed + seed)
        for row, qf in zip(group, qflat):
            output.append({**row, "flat_count": qf})
        diff = sum(a != b for a, b in zip(qada, qflat))
        mad = sum(abs(a-b) for a, b in zip(qada, qflat)) / len(group)
        print(f"seed={seed} steps={len(group)} total={sum(qada)} "
              f"different_steps={diff}/{len(group)} "
              f"mean_absolute_count_difference={mad:.4f}")
    if not output:
        raise ValueError("No input rows")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["seed", "step", "capacity",
                                                 "ada_count", "flat_count"])
        writer.writeheader()
        writer.writerows(output)
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
