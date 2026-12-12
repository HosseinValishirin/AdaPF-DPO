"""Train one count-only policy using a sealed reference replay."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
import torch
from ..count_only_reference.retained import retained_loss
from torch.optim import AdamW
from ..count_only_reference.count_rule import select
from .distributed_preference import require_single_process
from .policy_checkpoint import load_policy, save_policy, source_identity, verify_sft_tokenizer
from .policy_generation import write_responses
from .preference_batch import build_dpo_batch_features

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def json_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

@torch.inference_mode()
def fixture_scores(decoder, model, fixture):
    scores = []
    for branch in (fixture["chosen"], fixture["rejected"]):
        logits = model(input_ids=branch["input_ids"], attention_mask=branch["attention_mask"]).logits
        scores.append(decoder.token_logps_from_logits(logits, branch["labels"]).cpu())
    return torch.cat(scores)


def reload_and_generate(decoder, cfg, tokenizer, checkpoint, dtype, device, fixture, before, rows, dest):
    restored, saved_tokenizer = load_policy(checkpoint, cfg, cfg.pretrained_sft_dir, dtype,
                                            device, tokenizer=tokenizer)
    after = fixture_scores(decoder, restored, fixture)
    error = float((before - after).abs().max())
    (dest / "reload_check.json").write_text(json.dumps(dict(
        before=before.tolist(), unmerged_reload=after.tolist(), max_error=error,
        tolerance=.05, inference="unmerged_dpo_on_sft", dtype=str(dtype))))
    if not math.isfinite(error) or error > .05:
        raise ValueError("Unmerged checkpoint parity exceeds 0.05 nats/token")
    write_responses(decoder, restored, cfg, saved_tokenizer, rows, dest / "test_generations.jsonl")


def run(seed, arm, bundle, dest, padding_side="left"):
    require_single_process()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    frozen = json.loads((bundle/'training_manifest.json').read_text())[str(seed)]
    cfg = frozen['config']
    cache_file = bundle/f'seed{seed}/per_pair_reference_scores.csv'
    schedule_file = bundle/f'seed{seed}/schedule.csv'
    for p,h in [(cache_file,frozen['cache_hash']), (schedule_file,frozen['schedule_hash']),
                (cfg['runner'],cfg['runner_sha256']), (cfg['train_jsonl'],frozen['train_hash']),
                (cfg['test_jsonl'],frozen['test_hash']),
                (Path(cfg['sft_checkpoint'])/'adapter_model.safetensors',frozen['sft_hash'])]:
        if digest(p)!=h:
            raise ValueError(f"Input hash mismatch: {p}")
    cache, schedule = csv_rows(cache_file),csv_rows(schedule_file)
    data,test = json_rows(cfg['train_jsonl']),json_rows(cfg['test_jsonl'])
    assert len(cache)==len(data)==6765 and len(schedule)==106 and len(test)==352
    for i,(row,entry) in enumerate(zip(data,cache)):
        assert int(entry['seed'])==row['seed']==seed
        assert row['source_example_id']==entry['source_id']
        assert int(row['is_corrupted'])==int(entry['flipped'])
        assert int(entry['step'])==row['batch_index']==i//64
        assert int(entry['position'])==row['position_in_batch']==i%64
        assert int(entry['correct_eligible'])==int(float(entry['correct_gap'])<=.75)
    assert sum(int(s['ada_count']) for s in schedule)==sum(int(s['flat_count']) for s in schedule)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'provenance.json').write_text(json.dumps(dict(arm=arm, seed=seed, sources=frozen,
        manifest_sha256=digest(bundle/'training_manifest.json'),
        training_script_sha256=digest(__file__), selector_sha256=digest(Path(__file__).resolve().parents[1]/'count_only_reference/count_rule.py'),
        collator_sha256=digest(Path(__file__).with_name('preference_batch.py')), preference_padding_side=padding_side,
        deterministic=torch.are_deterministic_algorithms_enabled(), warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], inference='unmerged_dpo_on_sft_bf16',
        torch_version=torch.__version__, device=torch.cuda.get_device_name()),indent=2))
    spec=importlib.util.spec_from_file_location('frozen',cfg['runner'])
    cr=importlib.util.module_from_spec(spec); sys.modules['frozen']=cr; spec.loader.exec_module(cr)
    cr.seed_everything(seed)
    run_id=f'count_only_{arm}_seed{seed}'
    conf=cr.RunConfig(dataset_name='helpsteer2',output_dir=str(dest),base_model=cfg['base_model'],seed=seed,
        dpo_epochs=1.,dpo_batch_size=32,dpo_grad_accum=2,sft_lora_rank=16,dpo_lora_rank=16,lora_alpha=32,
        lora_dropout=.05,dpo_beta=.1,dpo_lr=5e-5,max_length=512,max_prompt_length=256,max_new_tokens=256,
        bf16=True,do_sample=True,temperature=1.,top_k=100,pretrained_sft_dir=cfg['sft_checkpoint'],
        pref_mode=('adapt' if arm=='adaptive' else 'gated_flat'),adapt_tau=.75,adapt_alpha=.75,adapt_ema_beta=.8,adapt_eps_hat_init=.5,
        candidate_name=run_id,eval_avg_reward=False)
    tok=cr.get_tokenizer(conf.base_model,padding_side='left')
    device=torch.device('cuda:0')
    # The sealed initializer loads these local sources before attaching the training adapter.
    if not Path(conf.base_model).is_dir():
        raise ValueError("Sealed replay requires the original local base checkpoint")
    # The policy is trained, recorded and reloaded in the same precision.
    if cr.get_dtype(conf) != torch.bfloat16:
        raise ValueError("Sealed replay requires a CUDA device with BF16 support")
    # The sealed SFT adapter names its original base by a site-specific path, so the
    # supplied base cannot be matched by hash; the manifest records it as unverified.
    sources = source_identity(conf.base_model, cfg['sft_checkpoint'], torch.bfloat16,
                              allow_unverified_base=True)
    verify_sft_tokenizer(sources, tok)
    policy,reference=cr.load_policy_and_reference_models(conf,cfg['sft_checkpoint'],device)
    policy.get_base_model()._preference_sources = sources
    initialization=hashlib.sha256()
    for name,parameter in policy.named_parameters():
        if parameter.requires_grad:
            initialization.update(name.encode())
            initialization.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    (dest/'initial_adapter.sha256').write_text(initialization.hexdigest()+'\n')
    del reference  # All reference gaps, including the loss offsets, come from the sealed replay.
    torch.cuda.empty_cache()
    optimizer=AdamW((p for p in policy.parameters() if p.requires_grad),lr=conf.dpo_lr,weight_decay=conf.dpo_weight_decay)
    scheduler=cr.make_linear_warmup_scheduler(optimizer,len(schedule))
    ema=.5
    with (dest/'training_trace.jsonl').open('x') as log:
        for t,s in enumerate(schedule):
            assert int(s['step'])==t and int(s['seed'])==seed
            batch=data[t*64:(t+1)*64]
            ref=torch.tensor([float(e['correct_gap']) for e in cache[t*64:(t+1)*64]],device=device,dtype=torch.float32)
            pieces = [
                build_dpo_batch_features(batch[i:i+32], tok, conf.max_prompt_length, conf.max_length,
                                         device, padding_side=padding_side)
                for i in range(0, len(batch), 32)
            ]
            policy.eval()
            with torch.no_grad():
                policy_gaps=[]
                for feat in pieces:
                    scores=[]
                    for kind in ('chosen','rejected'):
                        f=feat[kind]
                        scores.append(cr.token_logps_from_logits(policy(input_ids=f['input_ids'],attention_mask=f['attention_mask']).logits,f['labels']))
                    policy_gaps.append(scores[0]-scores[1])
                keep,eligible,drop,ema=select(arm,ref,torch.cat(policy_gaps),ema,s)
            policy.train(); optimizer.zero_grad(set_to_none=True)
            n_kept=int(keep.sum())
            update_loss=0.0
            for j,feat in enumerate(pieces):
                idx=slice(j*32,(j+1)*32)
                mask=keep[idx]
                if not mask.any(): continue
                both=cr.concatenate_chosen_rejected(feat['chosen'],feat['rejected'])
                logits=policy(input_ids=both['input_ids'],attention_mask=both['attention_mask']).logits
                scores=cr.token_logps_from_logits(logits,both['labels'])
                chosen,rejected=scores.chunk(2)
                margin=chosen-rejected-ref[idx]
                loss=retained_loss(margin,mask,n_kept,conf.dpo_beta)
                if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
                update_loss+=float(loss.detach())
                loss.backward()
                del logits, scores, chosen, rejected, margin, loss
            grad_norm=float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in policy.parameters() if p.grad is not None])))
            if not math.isfinite(grad_norm): raise ValueError("Nonfinite gradient norm")
            learning_rate=optimizer.param_groups[0]['lr']
            optimizer.step(); scheduler.step()
            ids=drop.tolist()
            log.write(json.dumps(dict(step=t,arm=arm,seed=seed,ema=ema,loss=update_loss,grad_norm=grad_norm,lr=learning_rate,eligible=eligible.tolist(),excluded=ids,
                excluded_ids=[batch[i]['source_example_id'] for i in ids],retained=n_kept,
                corrupt_excluded=sum(batch[i]['is_corrupted'] for i in ids)))+'\n'); log.flush()
    realized=json_rows(dest/'training_trace.jsonl')
    assert len(realized)==106
    expected=[int(s['ada_count' if arm=='adaptive' else 'flat_count']) for s in schedule]
    assert [len(r['excluded_ids']) for r in realized]==expected
    assert sum(expected)==sum(int(s['ada_count']) for s in schedule)
    ckpt=dest/'dpo_ckpt'
    policy.eval()
    fixture = build_dpo_batch_features(data[:3], tok, conf.max_prompt_length, conf.max_length,
                                       device, padding_side=padding_side)
    before = fixture_scores(cr, policy, fixture)
    del optimizer, scheduler
    save_policy(policy, tok, ckpt, conf)
    (dest/'live_scores.json').write_text(json.dumps(before.tolist()))
    del policy
    torch.cuda.empty_cache()
    reload_and_generate(cr, conf, tok, ckpt, torch.bfloat16, device, fixture, before, test, dest)
    output=json_rows(dest/'test_generations.jsonl')
    assert len(output)==352 and all(isinstance(r['generated'],str) and all(r[k]==src[k] for k in ('prompt','chosen','rejected')) for r,src in zip(output,test))
    (dest/'COMPLETE').write_text(run_id+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True,choices=range(42,47))
    parser.add_argument('--arm',choices=['adaptive','flat'],required=True)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument("--preference_padding_side", choices=["left", "right"], default="left")
    args=parser.parse_args()
    run(args.seed,args.arm,args.bundle,args.output,args.preference_padding_side)
