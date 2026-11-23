#!/usr/bin/env python3
"""Mean +/- sample SD across independent seeds (NOT per-case SD)."""
import argparse,json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--out',default=None);a=p.parse_args()
root=Path(a.run_root);data=[]
for folder in sorted(root.glob('seed_*')):
    result=folder/'test_metrics'/'summary.json'
    if not result.exists():continue
    row=json.loads(result.read_text())['results']
    data.append((folder.name,row))
if not data:raise SystemExit('No completed test results found; run evaluate.py first')
all_keys=sorted({(ds,metric) for seed,r in data for ds,metrics in r.items() if isinstance(metrics,dict)
                 for metric in metrics if metric!='n'})
summary={}
for ds,metric in all_keys:
    vals=[v[ds][metric] for _,v in data if ds in v and metric in v[ds]]
    summary[f'{ds}/{metric}']={'n_seeds':len(vals),'mean':float(np.mean(vals)),
                              'sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                              'per_seed':dict((s,r[ds][metric]) for s,r in data if ds in r)}
for scalar in ('source_macro_dice','source_to_PH2_gap'):
    vals=[r[scalar] for _,r in data if scalar in r]
    if vals:
        summary[scalar]={'n_seeds':len(vals),'mean':float(np.mean(vals)),
                         'sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                         'per_seed':{s:r[scalar] for s,r in data if scalar in r}}
out=Path(a.out) if a.out else root/'five_seed_summary.json'
out.write_text(json.dumps(summary,indent=2))
print(f'{len(data)} seeds included; {out}')
