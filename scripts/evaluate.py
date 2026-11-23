#!/usr/bin/env python3
"""Frozen-checkpoint inference on the audited test manifests.

Only the per-split test manifests are read; PH2 is evaluated exclusively from
final_test_ph2.json and is never allowed to influence any parameter choice.
The checkpoint must be bound to the same final_train.json used for training.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import re
from PIL import Image
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from susd.data import (LesionDataset, load_audit, load_split, validate_rows, DOMAINS)
from susd.model import SUSD_BNet,ModelConfig
from susd.metrics import evaluate_mask

ALLOWED = ('isic2016_test','isic2017_test','isic2018_test','ph2_test')
SOURCE_DOMAINS = ('ISIC2017','ISIC2018')


def source_mean_token(model, n, device):
    """Mean of the trained source-domain embeddings (used for PH2 zero-shot)."""
    if getattr(model, 'ssum', None) is None:
        return None
    w = model.ssum.emb.weight
    idx = [DOMAINS[d] for d in SOURCE_DOMAINS if d in DOMAINS]
    tok = w[idx].mean(dim=0, keepdim=True).to(device)
    return tok.expand(n, -1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifests',default='manifests')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--splits',nargs='+',default=['isic2017_test','isic2018_test','ph2_test'])
    p.add_argument('--out',default=None)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--amp',choices=['bf16','fp16','off'],default='bf16')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--ph2-token',choices=['mean','domain'],default='mean',
                   help='PH2 conditioning: mean of trained source embeddings (paper protocol) or its domain row')
    p.add_argument('--allow-unresolved-audit',action='store_true',
                   help='debug only: allow evaluation on a BLOCKED audit')
    p.add_argument(
        '--save-predictions',
        action='store_true',
        help='Save input images, GT masks and predicted masks as PNG'
    )
    a=p.parse_args()
    if set(a.splits)-set(ALLOWED):
        raise ValueError(f'Disallowed evaluation split: {sorted(set(a.splits)-set(ALLOWED))}')

    audit=load_audit(a.manifests)
    if audit.get('status')!='AUDITED':
        msg=f'Dataset audit status is {audit.get("status")}; evaluation results are not reportable'
        if not a.allow_unresolved_audit:
            raise RuntimeError(msg+'. Pass --allow-unresolved-audit for a debug run only.')
        print('WARNING: '+msg,flush=True)

    device=torch.device('cpu' if a.cpu else 'cuda:0')
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    cfg=ModelConfig(**c['config'])
    model=SUSD_BNet(cfg).to(device);model.load_state_dict(c['state']);model.eval()

    train_sha=hashlib.sha256((Path(a.manifests)/'final_train.json').read_bytes()).hexdigest()
    if c['stats'].get('manifest_sha256')!=train_sha:
        raise RuntimeError('Checkpoint was trained with different train statistics / manifest '
                           f"({c['stats'].get('manifest_sha256')} != {train_sha})")

    stats=c['stats'];size=int(c['train_args']['resolution'])
    out_path = Path(a.out) if a.out else Path(a.checkpoint).parent/'test_metrics'

    if a.save_predictions:
        pred_root = out_path / 'predictions'
        pred_root.mkdir(parents=True, exist_ok=True)
    amp=a.amp!='off' and device.type=='cuda'
    dtype=torch.bfloat16 if a.amp=='bf16' else torch.float16
    cases=[]
    with torch.inference_mode():
        # Evaluate one split at a time so a PH2 batch can never mix with source rows.
        for sp in a.splits:
            obj=load_split(a.manifests,sp,allow_blocked=bool(a.allow_unresolved_audit))
            rows=obj['rows']
            if not rows:
                print(f'WARNING: split {sp} is empty; skipped',flush=True)
                continue
            validate_rows(rows,sp)
            ds=LesionDataset(rows,resolution=size,mean=stats['mean'],std=stats['std'])
            loader=DataLoader(ds,batch_size=a.batch,num_workers=2,shuffle=False)
            for pack in loader:
                images=pack['image'].to(device);dom=pack['domain'].to(device)
                token=None
                if sp=='ph2_test' and a.ph2_token=='mean':
                    token=source_mean_token(model,len(images),device)
                with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):
                    out=model(images,dom,token=token)

                probs=out['logits'].float().sigmoid().cpu().numpy()
                gt=pack['mask'].numpy()

                for i in range(len(probs)):

                    # Binary prediction and ground truth
                    pred_mask = probs[i, 0] >= 0.5
                    gt_mask = gt[i, 0] >= 0.5

                    # Calculate metrics
                    metric = evaluate_mask(pred_mask, gt_mask)

                    # Save prediction visualizations
                    if a.save_predictions:

                        sample_name = (
                            f"{len(cases):05d}_"
                            f"{pack['dataset'][i]}_"
                            f"{pack['id'][i]}"
                        )

                        sample_name = re.sub(
                            r'[^a-zA-Z0-9_.-]', '_', str(sample_name)
                        )

                        save_dir = pred_root / sp
                        save_dir.mkdir(parents=True, exist_ok=True)

                        # Recover original RGB image from normalization
                        img = pack['image'][i].detach().cpu().numpy()
                        img = img.transpose(1, 2, 0)

                        mean = np.asarray(
                            stats['mean'], dtype=np.float32
                        ).reshape(1, 1, 3)

                        std = np.asarray(
                            stats['std'], dtype=np.float32
                        ).reshape(1, 1, 3)

                        img = np.clip(img * std + mean, 0, 1)

                        img = (img * 255).round().astype(np.uint8)

                        Image.fromarray(img).save(
                            save_dir / f'{sample_name}_input.png'
                        )

                        Image.fromarray(
                            gt_mask.astype(np.uint8) * 255
                        ).save(
                            save_dir / f'{sample_name}_gt.png'
                        )

                        Image.fromarray(
                            pred_mask.astype(np.uint8) * 255
                        ).save(
                            save_dir / f'{sample_name}_pred.png'
                        )

                        # Save probability map for optional analysis
                        prob_map = np.clip(probs[i, 0], 0, 1)

                        Image.fromarray(
                            (prob_map * 255).astype(np.uint8)
                        ).save(
                            save_dir / f'{sample_name}_prob.png'
                        )

                    cases.append(dict(
                        id=pack['id'][i],
                        dataset=pack['dataset'][i],
                        split=sp,
                        **metric
                    ))
                
    assert cases,'No requested test rows'
    path=Path(a.out) if a.out else Path(a.checkpoint).parent/'test_metrics'
    path.mkdir(parents=True,exist_ok=True)
    with (path/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    by=defaultdict(list)
    for r in cases:by[r['split']].append(r)
    metric_keys=[k for k in cases[0] if k not in ('id','dataset','split')]
    summary={sp:{k:float(np.mean([z[k] for z in rr])) for k in metric_keys} | {'n':len(rr)}
             for sp,rr in by.items()}
    if 'isic2017_test' in summary and 'isic2018_test' in summary:
        summary['source_macro_dice']=(summary['isic2017_test']['dice']+summary['isic2018_test']['dice'])/2
    if 'ph2_test' in summary and 'source_macro_dice' in summary:
        summary['source_to_PH2_gap']=summary['source_macro_dice']-summary['ph2_test']['dice']
    (path/'summary.json').write_text(json.dumps(dict(
        checkpoint=a.checkpoint, manifest_dir=str(a.manifests),
        train_manifest_sha256=train_sha, audit_status=audit.get('status'),
        ph2_token=a.ph2_token, results=summary),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
