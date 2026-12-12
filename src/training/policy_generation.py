"""Generate an ordered response file from a verified, already loaded policy."""

import json
import os

import torch


@torch.no_grad()
def write_responses(decoder, model, cfg, tokenizer, test_ds, out_path):
    model.eval()
    decoder.seed_everything(cfg.seed)
    total = len(test_ds)
    eos_ids = decoder.generation_eos_token_ids(tokenizer)
    rows_for_stats = []
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(test_ds):
            if i % 10 == 0:
                print(f"[GEN] {i}/{total} samples generated", flush=True)
            prompt = ex["prompt"]
            generation_prompt, prompt_changed = decoder.clean_prompt_for_generation(prompt)
            prompt_text = f"<|user|>\n{generation_prompt}\n<|assistant|>\n"

            toks = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_prompt_length,
            ).to(model.device)

            raw_generated, generated_new_tokens, stop_reason = decoder.generate_incremental_response(
                model=model,
                tokenizer=tokenizer,
                input_ids=toks["input_ids"],
                attention_mask=toks["attention_mask"],
                max_new_tokens=cfg.max_new_tokens,
                eos_ids=eos_ids,
                enable_sentence_boundary=True,
                sentence_boundary_min_tokens=60,
                do_sample=cfg.do_sample,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
            )
            generated = decoder.clean_generated_response(raw_generated)

            rec = {
                "prompt": prompt,
                "generation_prompt": generation_prompt,
                "generation_prompt_changed": prompt_changed,
                "chosen": ex["chosen"],
                "rejected": ex["rejected"],
                "method": decoder.ensure_candidate_name(cfg),
                "pref_mode": cfg.pref_mode,
                "raw_generated": raw_generated,
                "generated": generated,
                "generated_new_tokens": generated_new_tokens,
                "generation_stop_reason": stop_reason,
                "cleaning_changed": raw_generated != generated,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows_for_stats.append(rec)

    stats = decoder.generation_artifact_stats(rows_for_stats, cfg.max_new_tokens)
    stats_path = os.path.splitext(out_path)[0] + "_artifact_stats.json"
    decoder.save_json(stats, stats_path)
    print("[GEN_ARTIFACT_STATS] " + json.dumps(stats, sort_keys=True), flush=True)
