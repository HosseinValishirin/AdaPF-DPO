#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
$PYTHON src/controlled/controlled_mechanism_runner.py   --manifest configs/controlled/controlled_mechanism_grid.csv   --output-dir outputs/controlled_mechanism   --source-runner src/controlled/controlled_mechanism_runner.py
