"""Joint scoring of the ten accepted generations, preserving every test unit."""
from pathlib import Path
import csv, gc, hashlib, json, math, os, sys
from importlib.metadata import version
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from huggingface_hub import snapshot_download
import isolated_evaluator as reward
from implementation.validate_cells import validate
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evaluation'
SKY='Skywork/Skywork-Reward-V2-Llama-3.1-8B'
SKY_REV='cba2f842f3f1af2f1b2f0d35e794d789976390c5'
def prepare():
    hub=os.environ['HF_HUB_CACHE']
    for repo,revision in [(reward.URM_MODEL,reward.URM_REVISION),(SKY,SKY_REV),(reward.DEBERTA_MODEL_ID,reward.DEBERTA_REVISION)]:
        snapshot_download(repo_id=repo,revision=revision,cache_dir=hub)
    snapshot_download(repo_id=reward.PAIRRM_MODEL_ID,revision=reward.PAIRRM_REVISION,local_dir=str(ROOT/'pairrm_runtime'))
    # PairRM's pinned config loads its backbone by name with default revision.
    ref=Path(hub)/'models--microsoft--deberta-v3-large/refs/main'
    ref.parent.mkdir(exist_ok=True);ref.write_text(reward.DEBERTA_REVISION)
def score():
    OUT.mkdir(exist_ok=True); reward.PKG=ROOT
    assert version('llm-blender')=='0.0.2'
    (OUT/'evaluator_versions.json').write_text(json.dumps(dict(
        pairrm=reward.PAIRRM_REVISION,deberta=reward.DEBERTA_REVISION,urm=reward.URM_REVISION,skywork=SKY_REV,
        packages={k:version(k) for k in ('torch','transformers','llm-blender','huggingface-hub')},
        gpu=torch.cuda.get_device_name(),slurm_job=os.environ.get('SLURM_JOB_ID')),indent=2))
    validate(ROOT,ROOT/'policies')
    runs=[]; rows={}
    for seed in range(42,47):
        for arm in ('adaptive','flat'):
            name=f'count_only_{arm}_seed{seed}'
            path=ROOT/f'policies/seed{seed}_{arm}/test_generations.jsonl'
            rows[seed,arm]=reward.read_jsonl(path)
            runs.append(dict(seed=seed,method=arm,run_id=name,generation_jsonl=str(path)))
    reward.quality(runs)
    _,urms=reward.score_urm(runs,4)
    index={(r['seed'],r['method'],r['example_index']):float(r['urm']) for r in urms}
    assert len(index)==3520 and all(map(math.isfinite,index.values()))
    gc.collect();torch.cuda.empty_cache()
    blender=reward.load_pairrm(ROOT/'pairrm_runtime')
    details=[]
    for seed in range(42,47):
        a,b=rows[seed,'adaptive'],rows[seed,'flat']
        ids=[reward.prompt_id(r) for r in a]
        assert ids==[reward.prompt_id(r) for r in b] and len(set(ids))==352
        prompts=[r['prompt'] for r in a]
        first=[r['generated'] for r in a]; second=[r['generated'] for r in b]
        ab=blender.compare(prompts,first,second,mode='[A,B]',return_logits=True,batch_size=8,disable_tqdm=True)
        ba=blender.compare(prompts,first,second,mode='[B,A]',return_logits=True,batch_size=8,disable_tqdm=True)
        rank=blender.rank(prompts,[[x,y] for x,y in zip(first,second)],return_scores=False,batch_size=8)
        assert len(rank)==len(ab)==len(ba)==352
        for i,(x,y,r) in enumerate(zip(ab,ba,rank)):
            x,y=float(x),float(y); assert math.isfinite(x) and math.isfinite(y)
            margin=(x-y)/2; winner='a' if margin>0 else ('b' if margin<0 else 'tie')
            assert reward.decide(r)==winner,(seed,i,x,y,r)
            details.append(dict(seed=seed,index=i,prompt_id=ids[i],logit_ab=x,logit_ba=y,symmetric_margin=margin,
                adaptive_sha256=hashlib.sha256(first[i].encode()).hexdigest(),flat_sha256=hashlib.sha256(second[i].encode()).hexdigest(),
                urm_a=index[seed,'adaptive',i],urm_b=index[seed,'flat',i]))
    reward.write_csv(OUT/'pairrm.csv',details)
    del blender;gc.collect();torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(SKY,revision=SKY_REV,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(SKY,revision=SKY_REV,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',num_labels=1).eval()
    with torch.inference_mode():
        for r in details:
            for arm,key in [('adaptive','sky_a'),('flat','sky_b')]:
                e=rows[r['seed'],arm][r['index']]
                text=tok.apply_chat_template([dict(role='user',content=e['prompt']),dict(role='assistant',content=e['generated'])],tokenize=False,add_generation_prompt=False)
                if tok.bos_token and text.startswith(tok.bos_token): text=text[len(tok.bos_token):]
                inputs=tok(text,return_tensors='pt').to('cuda:0')
                assert inputs.input_ids.shape[1]<=16384
                r[key]=float(model(**inputs).logits[0,0]);assert math.isfinite(r[key])
    reward.write_csv(OUT/'paired_evaluators.csv',details)
    (OUT/'COMPLETE').write_text('1760 paired units\n')
if __name__=='__main__':
    if sys.argv[1]=='prepare': prepare()
    elif sys.argv[1]=='score': score()
    else: raise ValueError(sys.argv)
