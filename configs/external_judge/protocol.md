# Independent LLM-judge protocol for Anthropic HH transfer

## Dataset and comparisons

This evaluation compares the reported AdaPF-DPO configuration against three baselines on Anthropic HH transfer prompts:

- AdaPF-DPO vs vanilla DPO
- AdaPF-DPO vs fixed-q
- AdaPF-DPO vs RAPPO-style

AdaPF-DPO uses tau=0.75, alpha=0.75, lambda=0.8, and EMA initial value 0.5. Fixed-q uses q=4. RAPPO-style uses tau=0.5 and q=4.

For each method comparison, the evaluation uses 600 matched prompt instances: 200 from seed 42, 200 from seed 43, and 200 from seed 44. Each matched pair is judged in both response orders with method identities hidden and ties allowed.

This yields 600 statistical prompt-seed units per comparison, 1,200 individual judgments per comparison, and 3,600 individual judgments total.

## Judge model and request format

The judge used model `gpt-5.4-2026-03-05` through the OpenAI Responses API Batch endpoint `/v1/responses`. Requests used low reasoning effort, `max_output_tokens=180`, `store=false`, no tools, and a strict structured-output schema with fields `winner` and `brief_reason`. The generic prompt template is included in `judge_prompt_template.md`.

## Aggregation

W, L, and T are counted across individual judgments in both response orders. Each matched prompt-seed comparison contributes two judgments. For each individual judgment, AdaPF-DPO win receives score 1.0, tie receives score 0.5, and AdaPF-DPO loss receives score 0.0. The primary tie-adjusted AdaPF-DPO win rate is

```text
(W + 0.5 * T) / (W + L + T)
```

The two order-swapped judgments for the same prompt and training seed are retained as one cluster for bootstrap uncertainty. Confidence intervals are computed by bootstrapping these prompt-seed units with replacement. Order consistency is reported separately and is not used to replace the primary judgment-level W/L/T accounting.

## Aggregate results

| Comparison | W/L/T | Tie-adjusted AdaPF-DPO win rate | 95% CI |
|---|---:|---:|---:|
| AdaPF-DPO vs vanilla DPO | 346 / 34 / 820 | 0.630000 | [0.612500, 0.647500] |
| AdaPF-DPO vs fixed-q | 349 / 29 / 822 | 0.633333 | [0.615833, 0.650833] |
| AdaPF-DPO vs RAPPO-style | 202 / 474 / 524 | 0.386667 | [0.360417, 0.412917] |
