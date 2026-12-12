#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
rm -rf validation/external_judge_fixture_out
$PYTHON src/evaluation/aggregate_external_judge.py   --manifest tests/fixtures/judge_manifest_fixture.csv   --raw-output-jsonl tests/fixtures/judge_raw_fixture.jsonl   --output-dir validation/external_judge_fixture_out   --bootstrap-reps 100
