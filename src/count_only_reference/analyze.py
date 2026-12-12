"""Compute all endpoints from paired rows, weighting training seeds equally."""
import csv, hashlib, itertools, json, math, statistics, subprocess, sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
ev=root/'evaluation'
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pref(d): return 1.0 if d>0 else (0. if d<0 else .5)
mean=statistics.mean
def interval(x):
    assert len(x)==5
    return [float(v) for v in np.quantile([mean(z) for z in itertools.product(x,repeat=5)],[.025,.975])]
def main():
    assert (ev/'COMPLETE').exists()
    rows=read(ev/'paired_evaluators.csv')
    assert [(int(r['seed']),int(r['index'])) for r in rows]==[(s,i) for s in range(42,47) for i in range(352)]
    quality=read(ev/'quality_diagnostics.csv')
    byseed=[]; training=[]; phase=[]; moved=0; excluded=0
    for s in range(42,47):
        group=[r for r in rows if int(r['seed'])==s]
        u=[float(r['urm_a'])-float(r['urm_b']) for r in group]
        sk=[float(r['sky_a'])-float(r['sky_b']) for r in group]
        pa=[pref(float(r['symmetric_margin'])) for r in group]
        ab=[pref(float(r['logit_ab'])) for r in group]
        ba=[pref(-float(r['logit_ba'])) for r in group]
        sw=list(map(pref,sk));uw=list(map(pref,u))
        def agreement(x,y): return mean(a==b for a,b in zip(x,y))
        outcome=dict(seed=s,n=352,wins=pa.count(1),losses=pa.count(0),ties=pa.count(.5),pairrm=mean(pa),
           adaptive_first=mean(ab),adaptive_second=mean(ba),position_effect=mean(ab)-mean(ba),direction_disagreement=1-agreement(ab,ba),
           urm_adaptive=mean(float(r['urm_a']) for r in group),urm_flat=mean(float(r['urm_b']) for r in group),urm_delta=mean(u),
           urm_pref=mean(uw),skywork=mean(sw),sky_ties=sw.count(.5),sky_reward_delta=mean(sk),
           pairrm_sky_agree=agreement(pa,sw),pairrm_urm_agree=agreement(pa,uw),sky_urm_agree=agreement(sw,uw))
        byseed.append(outcome)
        vals={}
        cache=read(root/f'seed{s}/per_pair_reference_scores.csv')
        sched=read(root/f'seed{s}/schedule.csv')
        moved+=sum(max(0,int(r['ada_count'])-int(r['flat_count'])) for r in sched)
        excluded+=sum(int(r['ada_count']) for r in sched)
        for arm in ('adaptive','flat'):
            folder=root/f'source_policies/seed{s}_{arm}'
            trace=[json.loads(x) for x in (folder/'training_trace.jsonl').read_text().splitlines()]
            quota=[int(r['ada_count' if arm=='adaptive' else 'flat_count']) for r in sched]
            sizes=[len(v['excluded']) for v in trace]
            assert quota==sizes
            losses=[r['loss'] for r in trace]; grads=[r['grad_norm'] for r in trace]
            assert all(math.isfinite(x) for x in losses+grads)
            vals[arm]=sum(sizes)
            training.append(dict(seed=s,arm=arm,updates=len(trace),requested=sum(quota),actual=sum(sizes),shortfalls=0,
              loss_first=losses[0],loss_last=losses[-1],loss_mean=mean(losses),loss_max=max(losses),grad_min=min(grads),grad_max=max(grads),
              reload_error=json.loads((folder/'reload_check.json').read_text())['errors']['adapter_reload']))
            for period,lo,hi in [('early',0,53),('late',53,106),('all',0,106)]:
                sub=trace[lo:hi]; pairs=cache[lo*64:hi*64]
                corrupted=sum(int(r['flipped']) for r in pairs); clean=len(pairs)-corrupted
                dropped=sum(len(r['excluded']) for r in sub); bad=sum(r['corrupt_excluded'] for r in sub)
                phase.append(dict(seed=s,arm=arm,period=period,pairs=len(pairs),corruption_recall=bad/corrupted,clean_retention=1-(dropped-bad)/clean,excluded=dropped))
        assert vals['adaptive']==vals['flat']
    write(ev/'per_seed.csv',byseed);write(ev/'training_stability.csv',training);write(ev/'mechanism_by_phase.csv',phase)
    estimates=[]
    def add(k,x):
        lo,hi=interval(x); estimates.append(dict(metric=k,mean=mean(x),ci_low=lo,ci_high=hi))
    for k in ('pairrm','adaptive_first','adaptive_second','position_effect','direction_disagreement','urm_delta','urm_pref','skywork','sky_reward_delta','pairrm_sky_agree','pairrm_urm_agree','sky_urm_agree'):
        add(k,[r[k] for r in byseed])
    for k in ('empty_rate','very_short_rate','near_cap_rate','repeated_ngram_rate','marker_artifact_rate','mean_length'):
        q={(int(r['seed']),r['method']):float(r[k]) for r in quality}
        add(k+'_adaptive_minus_flat',[q[s,'adaptive']-q[s,'flat'] for s in range(42,47)])
    write(ev/'seed_cluster_intervals.csv',estimates)

if __name__ == '__main__':
    main()
