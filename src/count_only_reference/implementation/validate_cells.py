"""CPU-only verification of all ten completed cells before judge scoring."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def validate(bundle,policies):
    manifest=json.loads((bundle/'training_manifest.json').read_text())
    for seed in range(42,47):
        cfg=manifest[str(seed)]
        cache=list(csv.DictReader((bundle/f'seed{seed}/per_pair_reference_scores.csv').open()))
        sched=list(csv.DictReader((bundle/f'seed{seed}/schedule.csv').open()))
        init=[]; all_traces=[]
        test=jsonl(Path(cfg['config']['test_jsonl']))
        assert len(test)==352
        for arm,count_col in [('adaptive','ada_count'),('flat','flat_count')]:
            dest=bundle/'source_policies'/f'seed{seed}_{arm}'
            run_id=f'count_only_{arm}_seed{seed}'
            output=policies/dest.name
            assert (output/'COMPLETE').read_text().strip()==run_id
            provenance=json.loads((dest/'provenance.json').read_text())
            assert provenance['sources']==cfg and provenance['arm']==arm and provenance['seed']==seed
            init.append((dest/'initial_adapter.sha256').read_text())
            receipt=json.loads((output/'generation.json').read_text())
            assert receipt['loader']=='unmerged_dpo_on_sft_bf16' and receipt['test_sha256']==cfg['test_hash']
            assert receipt['adapter_sha256']==(dest/'unmerged_dpo_adapter/weights.sha256').read_text().strip()
            assert receipt['seed']==seed and receipt['arm']==arm
            assert receipt['outputs_sha256']==hashlib.sha256((output/'test_generations.jsonl').read_bytes()).hexdigest()
            trace=jsonl(dest/'training_trace.jsonl')
            assert len(trace)==len(sched)==106
            for t,(r,s) in enumerate(zip(trace,sched)):
                data=cache[t*64:(t+1)*64]
                elig=[i for i,v in enumerate(data) if float(v['correct_gap'])<=.75]
                assert r['step']==t and r['eligible']==elig and r['seed']==seed and r['arm']==arm
                ids=r['excluded']
                assert len(ids)==len(set(ids))==int(s[count_col])
                assert set(ids)<=set(elig) and r['excluded_ids']==[data[i]['source_id'] for i in ids]
                assert r['retained']==len(data)-len(ids)>0 and r['corrupt_excluded']==sum(int(data[i]['flipped']) for i in ids)
            all_traces.append(sum(len(r['excluded']) for r in trace))
            generations=jsonl(output/'test_generations.jsonl')
            assert len(generations)==352
            for r,src in zip(generations,test):
                assert r['method']==run_id and isinstance(r['generated'],str)
                assert all(r[k]==src[k] for k in ('prompt','chosen','rejected'))
        assert init[0]==init[1] and all_traces[0]==all_traces[1]
        print(seed,all_traces,'PASS')
if __name__=='__main__': validate(Path(sys.argv[1]),Path(sys.argv[2]))
