# Adaptive Preference Filtering for Large Language Model Alignment

Research code accompanying the AAAI-27 paper *Adaptive Preference Filtering for Large Language Model Alignment* (AdaPF-DPO). The repository contains the training code, the configurations, the evaluation scripts and compact numerical results for the experiments reported in the paper. It is research code, not a maintained software package.

## Method

AdaPF-DPO trains a LoRA policy with the DPO objective. In each optimizer batch, it filters out a number of comparisons that have weak support from the reference policy:

1. **Reference gate.** A comparison is a filtering candidate when the frozen SFT reference assigns it a chosen-minus-rejected log-probability gap ≤ τ, meaning the reference gives it weak support; this does not imply that the label is wrong.
2. **Adaptive count.** The fraction ε of candidates in each batch is tracked with an exponential moving average, ε̂ₜ = λ ε̂ₜ₋₁ + (1 − λ) εₜ. The method then removes qₜ = ⌊α ε̂ₜ B⌋ comparisons, capped at the number of candidates, where B is the batch size.
3. **Ranking.** Among the candidates, the method removes the pairs with the smallest absolute policy-minus-reference margin. The DPO loss is averaged over the retained pairs.

Reported setting: τ = 0.75, α = 0.75, λ = 0.8, ε̂₀ = 0.5, DPO β = 0.1, and a logical batch of 64 pairs.

Baselines and controls:

| Method | Rule |
|---|---|
| Vanilla DPO | No filtering |
| Fixed-q | Removes the q = 4 pairs with the smallest absolute margin in each batch |
| RAPPO-style | Reference-gated filtering with τ = 0.5 and q = 4 |
| Count-matched static | Same reference gate, with a fixed per-step count schedule (`configs/count_matched`) |
| Selection-rule ablations | Adaptive count, ranked by small margin, large margin, high DPO loss, or seeded random order |
| Count-only paired control | Adaptive versus gated-flat counts with identical totals under increasing corruption (`configs/count_only`) |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training at paper scale requires a CUDA GPU with BF16 support. The recorded experiments used Llama-3-8B on A100 and H100 GPUs. The regression tests run on CPU.

## Data and models

- **Base model:** `meta-llama/Meta-Llama-3-8B`. Pass `BASE_MODEL` as a Hub identifier, which needs gated access, or as a local Hugging Face directory.
- **Datasets:** the preference split of `nvidia/HelpSteer2` (`--dataset_name helpsteer2`) and `Anthropic/hh-rlhf` (`--dataset_name anthropic_hh`). Both are downloaded through `datasets`. `DATASET_PATH` overrides the source.
- **SFT:** every preference method starts from one shared SFT checkpoint per dataset. That checkpoint is a LoRA adapter (rank 16) or a merged model trained on the chosen responses. Trained weights are not distributed.
- **An SFT adapter trained elsewhere:** its `adapter_config.json` may name a base path that does not exist on your machine. In that case, set `SFT_BASE_UNVERIFIED=1` (or `--sft_base_unverified`) and point `BASE_MODEL` at the same base model. The checkpoint then records the base as unverified. The code cannot confirm that the supplied base is identical to the one used for SFT.

## Training

Run from the repository root. `scripts/train_preference.sh` uses the paper's model, LoRA, batch, learning-rate and decoding settings. Exact numbers depend on hardware, library versions and the distributed setup, so new runs are not expected to match the values in `results/` exactly.

```bash
export BASE_MODEL=meta-llama/Meta-Llama-3-8B
# 1. Shared SFT checkpoint (single process)
OUTPUT_DIR=outputs/hs2_sft bash scripts/train_preference.sh helpsteer2 sft
# 2. Preference training from that checkpoint
export SFT_DIR=outputs/hs2_sft/sft_ckpt
for m in adapt vanilla fixedq rappo; do
  OUTPUT_DIR=outputs/hs2_$m SEED=42 bash scripts/train_preference.sh helpsteer2 $m
done
```

**Optimizer profile.** By default the launcher uses `OPTIMIZER_PROFILE=adamw_warmup`: AdamW with a linear warmup to a constant learning rate, weight decay 0.01 and no gradient clipping. The main experiments in the paper used a constant learning rate, weight decay 1e-4 and gradient clipping at 1.0. To use these settings:

```bash
OPTIMIZER_PROFILE=adamw_constant_clipped DPO_WEIGHT_DECAY=1e-4 \
  OUTPUT_DIR=outputs/hs2_adapt SEED=42 bash scripts/train_preference.sh helpsteer2 adapt
```

Other methods are `count_matched_static` (HelpSteer2 seeds 42–44), `small_margin`, `large_margin`, `dpo_loss` and `random`. `NPROC=2` launches single-node data-parallel training with the same global batch. Each run writes the verified policy bundle (`dpo_ckpt/policy_bundle`), `test_generations.jsonl` and the filtering logs to `OUTPUT_DIR`.

Each runner is also a module with `--help`: `python -m src.training.adapf_dpo_runner`, `count_matched_control_runner` and `selection_rule_ablation_runner`.

### Paired count-only experiment

`results/count_only` holds the results of this experiment. The repository includes its sealed reference scores and count schedules (`configs/count_only`), the scripts that built them (`scripts/reference_replay`), the training, generation and evaluation code used for the experiment (`src/count_only_reference`), and a training entry point in `src/training` that has not been run end to end in this release:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m src.training.count_only_runner \
  --seed 42 --arm adaptive --bundle configs/count_only --output outputs/count_only/s42_adaptive
```

Rerunning it requires inputs that are **not included in this repository**. They must be placed under `inputs/` and must match the SHA-256 digests in `configs/count_only/training_manifest.json`:

| Input | Path | Verified by |
|---|---|---|
| Llama-3-8B base model (Hugging Face format) | `inputs/base_model` | Not verifiable; recorded as unverified |
| HelpSteer2 SFT LoRA adapter used for all seeds | `inputs/sft_reference` | `sft_hash` (adapter weights) |
| Training runner that defines model loading, scoring and decoding | `inputs/reference_runner.py` | `runner_sha256` |
| Increasing-corruption train/test files for seeds 42–46 | `inputs/seed{42..46}/{train,test}.jsonl` | `train_hash`, `test_hash` |

The reference-replay builders additionally need the per-run outputs (`SOURCE_RUN_DIR`). The URM evaluation step needs the per-run generations, which are also not included. Without these inputs, the experiment can be inspected through its results, sealed scores and code, but it cannot be rerun.

The output diagnostics in `results/count_only/quality_diagnostics.csv` come from `src/count_only_reference/isolated_evaluator.py` and use these definitions. Lengths are counted in generated tokens out of a maximum of 256.

| Diagnostic | Definition |
|---|---|
| Empty | Generated text is empty or whitespace only |
| Very short | At most 5 generated tokens (empty responses included) |
| Near cap | At least 250 generated tokens |
| Repeated n-gram | At least 5 words, and fewer than 80% of the word 4-grams are unique |
| Role marker | A literal `<\|…\|>` chat delimiter, or a line starting with User:, Assistant:, Human:, System: or Bot: |

These definitions differ from the output diagnostics used for the main HelpSteer2 and Anthropic HH tables, so rates are not comparable across the two.

## Evaluation

```bash
# PairRM comparison of two trained methods on matched prompts
INPUT_MANIFEST=outputs/pairrm/adapt_vs_vanilla_seed42.csv \
  OUTPUT_CSV=outputs/pairrm/adapt_vs_vanilla_seed42_scored.csv bash scripts/run_pairrm_helpsteer2.sh
# Same for Anthropic HH: scripts/run_pairrm_anthropic_hh.sh
# Recompute the packaged summary tables and check the parser fixtures (CPU)
bash scripts/reproduce_compact_results.sh
# Controlled synthetic mechanism study (CPU)
bash scripts/run_controlled_mechanism.sh
```

PairRM compares the responses of two trained methods on the same test prompts, not responses against the dataset's chosen answers. For each method pair and seed, build a CSV or JSONL file with one row per prompt: `prompt`, `candidate_response` (method A's `generated` text) and `reference_response` (method B's `generated` text), taken from the methods' `test_generations.jsonl`. Optional `method`, `seed` and `example_id` columns are carried through to the output. The script reports wins, ties and a tie-adjusted win rate for method A.

`src/evaluation/aggregate_pairrm_round_robin.py` combines pairwise counts (`method_a`, `method_b`, `wins_a`, `ties`, `wins_b`, `seed`) into per-method round-robin scores. The LLM-judge protocol and prompt are in `configs/external_judge`, and the aggregation script is `src/evaluation/aggregate_external_judge.py`.

## Tests

```bash
HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -p 'test_*.py' -v
python tests/check_generation_quality.py
```

The tests build tiny Llama models in memory. They cover token and label positions against an unpadded reference computation, retained-loss gradients, selection and quota rules, serial versus two-process gradient agreement, and checkpoint round trips with identity checks.

## Repository structure

```
configs/          Method settings, count schedules, sealed count-only inputs, judge protocol
results/          Compact per-seed and aggregate results reported in the paper (CSV/JSON)
scripts/          Training and evaluation launchers; reference-replay builders
src/training/     Training code (entry points, batching, distributed, checkpoints)
src/count_only_reference/  Training, generation and evaluation code of the paired count-only experiment
src/evaluation/   PairRM, Skywork and LLM-judge scoring and aggregation
src/controlled/   Synthetic mechanism simulator
src/analysis/     Recomputation of the packaged summaries
tests/            CPU tests and fixtures
```

## Validation status and limitations

- The training code in `src/training` is tested on CPU with small models only. GPU and NCCL behavior, BF16 training dynamics at 8B scale, and checkpoint parity on Llama-3-8B have not been validated with this code.
- The paired count-only experiment needs inputs that are not included (see above). Its SFT adapter names a site-specific base path, so the replay records its base as unverified.
- Multi-process runs require an existing SFT checkpoint. SFT, evaluation-only and count-only runs are single-process.

## Citation

```bibtex
@inproceedings{valishirin2027adaptive,
  title     = {Adaptive Preference Filtering for Large Language Model Alignment},
  author    = {Valishirin, Hossein and Chemingui, Yassine and Yan, Yan and Wei, Honghao and Doppa, Jana},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

This project is released under the MIT License (see `LICENSE`).
