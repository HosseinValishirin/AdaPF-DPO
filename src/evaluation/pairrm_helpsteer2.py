#!/usr/bin/env python3
"""PairRM scoring for generated-response manifests.

Input CSV/JSONL rows must contain: prompt, candidate_response, reference_response.
Optional identifier columns such as example_id, method, seed, and run_id are
preserved in the output.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

def read_rows(path: Path):
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input_manifest', required=True, type=Path)
    ap.add_argument('--output_csv', required=True, type=Path)
    ap.add_argument('--pairrm_model', default='llm-blender/PairRM')
    ap.add_argument('--batch_size', type=int, default=8)
    args=ap.parse_args()
    import llm_blender
    blender=llm_blender.Blender()
    blender.loadranker(args.pairrm_model)
    rows=read_rows(args.input_manifest)
    prompts=[r['prompt'] for r in rows]
    candidates=[[r['candidate_response'], r['reference_response']] for r in rows]
    ranks=blender.rank(prompts, candidates, return_scores=False, batch_size=args.batch_size)
    out=[]
    cand_wins=ties=ref_wins=0
    for r,rank in zip(rows,ranks):
        c_rank, ref_rank = int(rank[0]), int(rank[1])
        if c_rank < ref_rank:
            winner='candidate'; cand_wins+=1
        elif ref_rank < c_rank:
            winner='reference'; ref_wins+=1
        else:
            winner='tie'; ties+=1
        keep={k:v for k,v in r.items() if k not in {'prompt','candidate_response','reference_response'}}
        keep.update({'candidate_rank':c_rank,'reference_rank':ref_rank,'winner':winner})
        out.append(keep)
    write_csv(args.output_csv,out)
    n=len(rows); tie_adjusted=(cand_wins+0.5*ties)/n if n else 0.0
    print(json.dumps({'n':n,'candidate_wins':cand_wins,'ties':ties,'reference_wins':ref_wins,'candidate_tie_adjusted_win_rate':tie_adjusted}, indent=2))
if __name__=='__main__': main()
