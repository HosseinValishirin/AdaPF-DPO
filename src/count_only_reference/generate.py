"""Generate one cell from its saved DPO adapter on its exact SFT backbone."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from resume_decode import generate
import fcntl

ROOT=Path(__file__).resolve().parent
seed=int(sys.argv[1])
arm=sys.argv[2]
assert seed in range(42,47) and arm in ('adaptive','flat')
assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
torch.use_deterministic_algorithms(True,warn_only=False)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True

def commit(path, value):
    tmp=path.with_suffix('.writing')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

frozen=json.loads((ROOT/'training_manifest.json').read_text())[str(seed)]
cfg=frozen['config']
name=f'seed{seed}_{arm}'
source=ROOT/'source_policies'/name
adapter=source/'unmerged_dpo_adapter'
adapter_hash=(adapter/'weights.sha256').read_text().strip()
assert digest(adapter/'adapter_model.safetensors')==adapter_hash
assert digest(cfg['runner'])==cfg['runner_sha256']
assert digest(cfg['test_jsonl'])==frozen['test_hash']
assert digest(Path(cfg['sft_checkpoint'])/'adapter_model.safetensors')==frozen['sft_hash']
prov=json.loads((source/'provenance.json').read_text())
assert prov['sources']==frozen and (prov['seed'],prov['arm'])==(seed,arm)
dest=ROOT/'policies'/name
dest.mkdir(parents=True,exist_ok=True)
lock=(dest/'.generation.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (dest/'COMPLETE').exists():
    receipt=json.loads((dest/'generation.json').read_text())
    assert (dest/'COMPLETE').read_text().strip()==f'count_only_{arm}_seed{seed}'
    assert receipt['adapter_sha256']==adapter_hash and receipt['test_sha256']==frozen['test_hash']
    assert receipt['outputs_sha256']==digest(dest/'test_generations.jsonl')
    sys.exit(0)
# The seed-43 adaptive generation was completed from a verified 335-row prefix.
if (seed,arm)==(43,'adaptive'):
    prefix=dest/'test_generations.jsonl'
    with prefix.open('rb') as f:
        sealed=b''.join(f.readline() for _ in range(335))
    if hashlib.sha256(sealed).hexdigest()!='4069bebce2e2ac77c2a9249f7ec94d15b50e5eba12e3f71f8f765304b187dade':
        raise ValueError('Previously verified 335-row prefix changed')
spec=importlib.util.spec_from_file_location('frozen',cfg['runner'])
cr=importlib.util.module_from_spec(spec)
sys.modules['frozen']=cr
spec.loader.exec_module(cr)
run_id=f'count_only_{arm}_seed{seed}'
conf=cr.RunConfig(dataset_name='helpsteer2',base_model=cfg['base_model'],output_dir=str(dest),
    pretrained_sft_dir=cfg['sft_checkpoint'],seed=seed,bf16=True,max_prompt_length=256,max_length=512,
    max_new_tokens=256,do_sample=True,temperature=1.,top_k=100,candidate_name=run_id,
    pref_mode='adapt' if arm=='adaptive' else 'gated_flat')
tok=cr.get_tokenizer(conf.base_model,padding_side='left')
inputs=[json.loads(line) for line in Path(cfg['test_jsonl']).read_text().splitlines()]
assert len(inputs)==352
backbone=cr.load_sft_backbone(conf,cfg['sft_checkpoint'],torch.bfloat16)
model=PeftModel.from_pretrained(backbone,str(adapter),is_trainable=False).to('cuda:0').eval()
assert model.active_adapters and not any(getattr(m,'merged',False) for m in model.modules())
out=dest/'test_generations.jsonl'
cr.seed_everything(seed)
generate(cr,model,conf,tok,inputs,str(out))
rows=[json.loads(line) for line in out.read_text().splitlines()]
assert len(rows)==352 and all(r['method']==run_id and isinstance(r['generated'],str)
    and all(r[k]==src[k] for k in ('prompt','chosen','rejected')) for r,src in zip(rows,inputs))
commit(dest/'generation.json', json.dumps(dict(seed=seed,arm=arm,loader='unmerged_dpo_on_sft_bf16',
    source=str(source.resolve()),adapter_sha256=adapter_hash,sft_sha256=frozen['sft_hash'],
    test_sha256=frozen['test_hash'], runner_sha256=cfg['runner_sha256'],outputs_sha256=digest(out),
    slurm_job=os.environ.get('SLURM_JOB_ID')),indent=2))
commit(dest/'COMPLETE', run_id+'\n')
