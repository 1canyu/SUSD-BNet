#!/usr/bin/env python3
"""Paired seed-and-case bootstrap of full SUSD-BNet versus ONE of its ablations.
Reads evaluation/cases.csv of identical audited held-out cases, no model fitting.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--full-root',default='runs/full')
p.add_argument('--ablation-root',required=True)
p.add_argument('--metric',default='dice',choices=['dice','iou','hd95','asd','boundary_f1'])
p.add_argument('--dataset',default='ph2_test',choices=['ph2_test','isic2017_test','isic2018_test','source_macro'])
p.add_argument('--repeats',type=int,default=2000);p.add_argument('--seed',type=int,default=2026)
p.add_argument('--out',default=None)
a=p.parse_args()

def get(root):
    out={}
    for path in sorted(Path(root).glob('seed_*/test_metrics/cases.csv')):
        seed=path.parent.parent.name
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        out[seed]={(r['split'],r['id']):float(r[a.metric]) for r in rows}
    return out
f=get(a.full_root);b=get(a.ablation_root)
seeds=sorted(set(f)&set(b))
if len(seeds)<2:raise SystemExit('Need >=2 common seeds with completed cases.csv')
sets=['isic2017_test','isic2018_test'] if a.dataset=='source_macro' else [a.dataset]
keys={}
for s in sets:
    keys[s]=sorted(set.intersection(*(set(k for k in f[seed] if k[0]==s) & set(k for k in b[seed] if k[0]==s)
                                      for seed in seeds)))
    if not keys[s]:raise SystemExit(f'No paired cases for {s}')
    for seed in seeds:
        if set(k for k in f[seed] if k[0]==s)!=set(k for k in b[seed] if k[0]==s):
            raise ValueError(f'Case manifests differ between full and ablation at seed {seed} on {s}')
rng=np.random.default_rng(a.seed)

def compute(seed_indices,case_indices):
    diffs=[]
    for dataset in sets:
        kk=np.array(keys[dataset],dtype=object)
        idx=case_indices[dataset]
        per=[]
        for j in seed_indices:
            seed=seeds[j]
            per.append(np.mean([f[seed][tuple(kk[i])]-b[seed][tuple(kk[i])] for i in idx]))
        diffs.append(np.mean(per))
    return float(np.mean(diffs))
observed=compute(range(len(seeds)),{ds:np.arange(len(keys[ds])) for ds in sets})
boot=[]
for _ in range(a.repeats):
    sampled_seeds=rng.integers(0,len(seeds),size=len(seeds))
    sampled_cases={ds:rng.integers(0,len(keys[ds]),size=len(keys[ds])) for ds in sets}
    boot.append(compute(sampled_seeds,sampled_cases))
ci=np.quantile(boot,[.025,.975])
result=dict(full=a.full_root,ablation=a.ablation_root,endpoint=a.dataset,metric=a.metric,
            seeds=seeds,n_cases={x:len(keys[x]) for x in sets},difference=observed,ci95=ci.tolist(),
            bootstrap_replicates=a.repeats,direction='full_minus_ablation',
            note='Inference is exploratory if variants/hypotheses were selected after inspecting test scores.')
out=Path(a.out) if a.out else Path(a.ablation_root)/f'paired_{a.dataset}_{a.metric}.json'
out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
