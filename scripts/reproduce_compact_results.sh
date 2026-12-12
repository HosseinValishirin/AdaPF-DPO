#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
$PYTHON src/analysis/recompute_packaged_summaries.py
bash scripts/run_external_judge_parser_fixture.sh
