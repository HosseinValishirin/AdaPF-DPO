#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python3}
INPUT_MANIFEST=${INPUT_MANIFEST:?Set INPUT_MANIFEST to a CSV/JSONL with prompt,candidate_response,reference_response}
OUTPUT_CSV=${OUTPUT_CSV:-outputs/pairrm_anthropic_hh.csv}
PAIRRM_MODEL=${PAIRRM_MODEL:-llm-blender/PairRM}
BATCH_SIZE=${BATCH_SIZE:-8}
$PYTHON src/evaluation/pairrm_anthropic_hh.py \
  --input_manifest "$INPUT_MANIFEST" \
  --output_csv "$OUTPUT_CSV" \
  --pairrm_model "$PAIRRM_MODEL" \
  --batch_size "$BATCH_SIZE"
