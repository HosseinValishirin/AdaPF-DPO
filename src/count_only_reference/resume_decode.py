"""Frozen generation loop with an already loaded model."""
import os
import json
from pathlib import Path
import hashlib
from resume_rows import read_prefix, SamplingStream, validate_row

def generate(cr,model,cfg,tokenizer,test_ds,out_path):
    model.eval()

    total = len(test_ds)
    eos_ids = cr.generation_eos_token_ids(tokenizer)
    bad_words_ids = cr.generation_bad_words_ids(tokenizer)
    path = Path(out_path)
    rows_for_stats, draws = read_prefix(path, cr, cfg, test_ds)
    prefix = len(rows_for_stats)
    prefix_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else hashlib.sha256(b'').hexdigest()
    stream = SamplingStream(model.device, cfg, draws)
    print(f"[RESUME] rows={prefix} draws={draws} prefix_sha256={prefix_hash} stride={stream.stride}", flush=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(prefix, total):
            ex = test_ds[i]
            if i % 10 == 0:
                print(f"[GEN] {i}/{total} samples generated", flush=True)
            prompt = ex["prompt"]
            generation_prompt, prompt_changed = cr.clean_prompt_for_generation(prompt)
            prompt_text = f"<|user|>\n{generation_prompt}\n<|assistant|>\n"

            toks = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_prompt_length,
            ).to(model.device)

            raw_generated, generated_new_tokens, stop_reason = cr.generate_incremental_response(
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
            generated = cr.clean_generated_response(raw_generated)
            
            rec = {
                "prompt": prompt,
                "generation_prompt": generation_prompt,
                "generation_prompt_changed": prompt_changed,
                "chosen": ex["chosen"],
                "rejected": ex["rejected"],
                "method": cr.ensure_candidate_name(cfg),
                "pref_mode": cfg.pref_mode,
                "raw_generated": raw_generated,
                "generated": generated,
                "generated_new_tokens": generated_new_tokens,
                "generation_stop_reason": stop_reason,
                "cleaning_changed": raw_generated != generated,
            }
            stream.verify(validate_row(cr, cfg, ex, rec))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            rows_for_stats.append(rec)

    stats = cr.generation_artifact_stats(rows_for_stats, cfg.max_new_tokens)
    stats_path = os.path.splitext(out_path)[0] + "_artifact_stats.json"
    cr.save_json(stats, stats_path)
    print("[GEN_ARTIFACT_STATS] " + json.dumps(stats, sort_keys=True), flush=True)

