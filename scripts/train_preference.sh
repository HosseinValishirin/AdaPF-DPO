#!/usr/bin/env bash
# Run from the project root. Set BASE_MODEL, SFT_DIR, and OUTPUT_DIR for
# preference training; SFT uses OUTPUT_DIR/sft_ckpt as its destination.
#
# Optimizer profiles (OPTIMIZER_PROFILE):
#   adamw_warmup (default)  AdamW, linear warmup then constant LR, weight decay 0.01,
#                           no gradient clipping.
#   adamw_constant_clipped  Constant LR, weight decay 1e-4, global gradient clipping 1.0,
#                           the optimizer settings reported for the main experiments:
#     OPTIMIZER_PROFILE=adamw_constant_clipped DPO_WEIGHT_DECAY=1e-4 \
#       bash scripts/train_preference.sh helpsteer2 adapt
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 {helpsteer2|anthropic_hh} {sft|vanilla|adapt|fixedq|rappo|count_matched_static|small_margin|large_margin|dpo_loss|random}" >&2
  exit 2
fi
dataset=$1
method=$2
case $dataset in helpsteer2|anthropic_hh) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2 ;; esac
nproc=${NPROC:-1}
if ! [[ $nproc =~ ^[1-9][0-9]*$ ]] || (( 32 % nproc != 0 )); then
  echo "NPROC must be a positive divisor of the global microbatch size (32)" >&2
  exit 2
fi
if (( ${WORLD_SIZE:-1} > 1 )); then
  echo "Invoke this launcher once outside torchrun" >&2
  exit 2
fi
python=${PYTHON:-python3}
seed=${SEED:-42}
module=src.training.adapf_dpo_runner
sft_batch=8
sft_accum=12
if [[ $dataset == anthropic_hh ]]; then
  sft_batch=16
  sft_accum=6
fi
args=(--dataset_name "$dataset" --base_model "${BASE_MODEL:?Set BASE_MODEL to the base model identifier or directory}"
      --output_dir "${OUTPUT_DIR:?Set OUTPUT_DIR to the training output directory}" --seed "$seed"
      --sft_epochs 1 --dpo_epochs 1 --sft_batch_size "$sft_batch" --sft_grad_accum "$sft_accum"
      --dpo_batch_size 32 --dpo_grad_accum 2 --sft_lora_rank 16 --dpo_lora_rank 16
      --lora_alpha 32 --lora_dropout 0.05 --dpo_lr 5e-5 --dpo_beta 0.1
      --max_length 512 --max_prompt_length 256 --max_new_tokens 256 --bf16
      --do_sample --temperature 1.0 --top_k 100 --save_generations_csv --logging_steps 20)
if [[ -n ${DATASET_PATH:-} ]]; then args+=(--dataset_path "$DATASET_PATH"); fi
if [[ $method != sft ]]; then
  args+=(--pretrained_sft_dir "${SFT_DIR:?Set SFT_DIR to the shared SFT checkpoint}"
         --optimizer_profile "${OPTIMIZER_PROFILE:-adamw_warmup}")
  if [[ -n ${DPO_WEIGHT_DECAY:-} ]]; then args+=(--dpo_weight_decay "$DPO_WEIGHT_DECAY"); fi
  if [[ ${SFT_BASE_UNVERIFIED:-0} == 1 ]]; then args+=(--sft_base_unverified); fi
fi
case $method in
  sft)
    if (( nproc != 1 )); then echo "SFT requires NPROC=1" >&2; exit 2; fi
    args+=(--sft_only --pref_mode vanilla) ;;
  vanilla) args+=(--pref_mode vanilla) ;;
  adapt|small_margin|large_margin|dpo_loss|random)
    args+=(--pref_mode adapt --adapt_tau 0.75 --adapt_alpha 0.75 --adapt_ema_beta 0.8 --adapt_eps_hat_init 0.5)
    if [[ $method != adapt ]]; then
      module=src.training.selection_rule_ablation_runner
      args+=(--selection_rule "$method")
    fi ;;
  fixedq) args+=(--pref_mode fixedq --fixed_q 4) ;;
  rappo) args+=(--pref_mode rappo --adapt_tau 0.5 --fixed_q 4) ;;
  count_matched_static)
    if [[ $dataset != helpsteer2 ]]; then echo "The packaged schedules require HelpSteer2" >&2; exit 2; fi
    schedule="configs/count_matched/seed${seed}_static_schedule.json"
    if [[ ! -f $schedule ]]; then echo "Missing schedule: $schedule" >&2; exit 2; fi
    module=src.training.count_matched_control_runner
    args+=(--pref_mode count_matched_static --count_match_schedule_path "$schedule"
           --mechanism_log_path "$OUTPUT_DIR/filtering_counts.csv") ;;
  *) echo "Unknown method: $method" >&2; exit 2 ;;
esac
if (( nproc == 1 )); then
  # Trainer also uses this visibility limit during an SFT-only invocation.
  devices=${CUDA_VISIBLE_DEVICES-0}
  export CUDA_VISIBLE_DEVICES=${devices%%,*}
  exec "$python" -m "$module" "${args[@]}"
fi
exec "$python" -m torch.distributed.run --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
  --local-addr=127.0.0.1 --nnodes=1 --nproc-per-node="$nproc" \
  --module "$module" "${args[@]}"
