import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

seed=int(sys.argv[1])
assert seed in (43,44,45,46)
out = Path(os.environ["REFERENCE_REPLAY_OUTPUT"])
(out/'batches').mkdir(parents=True,exist_ok=True)
cell = Path(os.environ["SOURCE_RUN_DIR"])
cfg = json.loads((cell/'run_config.json').read_text())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(cfg['runner']) == cfg['runner_sha256'] == 'c0cb565999967253f0e78246fea4437d5f3b618ea09003ac436c42e9b0b541fc'
assert sha(cfg['train_jsonl']) == {42: '3fb0d27ed0159dea9f8361436eb85419822531ced9d37f276000b80b8b8f5666', 43: '9d875857aa443b64e90d17ae47a4ff69c85eb9ae0c48f72a8683c05734908354', 44: '13389e0d1ee022bc060fea1005d9c7147271e6714d995b25d85be0693a3764e8', 45: '72398d88a2a6b5fafb3b0ab24125ba9dc6afcfc48552b16d1f1633428562932c', 46: '467a6ee662b1674612c831d72cecc5ec5c1394f37311a6792e4169f87c1a5045'}[seed]
assert sha(Path(cfg['sft_checkpoint'])/'adapter_model.safetensors') == '4f3e399281c081568641666df3be39b45b6c5531297dd365f8cd99b446230cb8'
spec = importlib.util.spec_from_file_location('frozen',cfg['runner'])
cr = importlib.util.module_from_spec(spec)
sys.modules['frozen']=cr
spec.loader.exec_module(cr)
rows = [json.loads(x) for x in Path(cfg['train_jsonl']).read_text().splitlines()]
history = list(csv.DictReader((cell/'mechanism_step_log.csv').open()))
assert len(history)==106 and len(rows)==6765
assert len({r['source_example_id'] for r in rows})==6765
for t,h in enumerate(history):
    batch = rows[t*64:(t+1)*64]
    assert h['source_example_ids'].split(';') == [r['source_example_id'] for r in batch]
    assert all((r['batch_index'],r['position_in_batch'],r['seed'])==(t,j,seed) for j,r in enumerate(batch))
    assert int(h['realized_corruption_count'])==sum(r['is_corrupted'] for r in batch)
cr.seed_everything(seed)
tok = cr.get_tokenizer(cfg['base_model'],padding_side='left')
ref = cr.load_sft_backbone(SimpleNamespace(base_model=cfg['base_model']),cfg['sft_checkpoint'],torch.bfloat16).eval().requires_grad_(False).cuda()
dev='cuda'
def prepare(batch):
    old=cr.build_dpo_batch_features(batch,tok,256,512,dev)
    for kind in ('chosen','rejected'):
        f=old[kind]
        fixed=torch.full_like(f['labels'],-100)
        for i,m in enumerate(f['attention_mask']):
            n=int(m.sum())
            fixed[i,-n:]=f['labels'][i,:n]
        valid=fixed!=-100
        assert torch.equal(fixed[valid],f['input_ids'][valid]) and (f['attention_mask'][valid]==1).all()
        f['correct']=fixed
    return old
@torch.inference_mode()
def scores(batch):
    result={}
    for kind,f in prepare(batch).items():
        if kind not in ('chosen','rejected'): continue
        logits=ref(input_ids=f['input_ids'],attention_mask=f['attention_mask']).logits
        for mode,col in [('correct','correct'),('legacy','labels')]:
            result[mode,kind]=cr.token_logps_from_logits(logits,f[col]).cpu().tolist()
        del logits
    return result
@torch.inference_mode()
def oracle(r,kind):
    prompt=tok.encode('<|user|>\n'+r['prompt']+'\n<|assistant|>\n',add_special_tokens=False)[:256]
    resp=tok.encode(r[kind],add_special_tokens=False)[:511-len(prompt)]+[tok.eos_token_id]
    ids=torch.tensor([prompt+resp],device=dev)
    pred=ref(input_ids=ids).logits[0,len(prompt)-1:-1].float()
    return -F.cross_entropy(pred,ids[0,len(prompt):]).item()

checks=[]
# Test the production shapes in the first, first post-shift and final (short) chunks.
for start in (0,53*64,105*64+32):
    chunk=rows[start:start+32]
    sc=scores(chunk)
    for j in (0,len(chunk)//2,len(chunk)-1):
        r=chunk[j]
        o=[oracle(r,k) for k in ('chosen','rejected')]
        b=[sc['correct',k][j] for k in ('chosen','rejected')]
        checks.append(dict(index=start+j,oracle=o,batched=b,max_error=max(abs(x-y) for x,y in zip(o,b)),gap_error=abs((o[0]-o[1])-(b[0]-b[1])),gate_matches=((o[0]-o[1]<=.75)==(b[0]-b[1]<=.75))))
(out/'oracle.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),checks=checks,torch=torch.__version__),indent=2))
assert all(x['max_error']<=.05 and x['gap_error']<=.05 and x['gate_matches'] for x in checks),checks
print('ORACLE PASS',flush=True)
for t,h in enumerate(history):
    path=out/f'batches/{t:03}.csv'
    if path.exists(): continue
    records=[]
    for j in range(0,int(h['logical_batch_size']),32):
        chunk=rows[t*64+j:min((t+1)*64,t*64+j+32)]
        sc=scores(chunk)
        for i,r in enumerate(chunk):
            d=dict(seed=seed,step=t,position=j+i,source_id=r['source_example_id'],flipped=int(r['is_corrupted']),rate=r['target_epsilon'])
            for mode in ('legacy','correct'):
                a,b=(sc[mode,k][i] for k in ('chosen','rejected'))
                assert math.isfinite(a) and math.isfinite(b)
                d.update({mode+'_chosen':a,mode+'_rejected':b,mode+'_gap':a-b,mode+'_eligible':int(a-b<=.75)})
            records.append(d)
    with path.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    path.with_suffix('.tmp').replace(path)
    if t%10==0: print('step',t,flush=True)
