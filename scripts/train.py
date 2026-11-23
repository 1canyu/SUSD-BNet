#!/usr/bin/env python3
"""Single-GPU / torchrun DDP training, validation-only model selection.

Protocol v3: reads the audited per-split manifests and refuses to run unless
  * final_audit.json status is AUDITED (unless --allow-unresolved-audit is given
    for a debug/smoke run), and
  * train_stats.json is bound to the exact bytes of final_train.json.

Run: torchrun --standalone --nproc_per_node=3 scripts/train.py ...
"""
import argparse, csv, json, math, os, random, sys, time, hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from susd.model import SUSD_BNet, ModelConfig
from susd.data import (LesionDataset, losses, load_audit, load_split,
                       validate_rows, check_stats_binding)


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--manifests',default='manifests',help='directory holding final_train.json / final_val.json / final_audit.json')
    p.add_argument('--stats',default='manifests/train_stats.json')
    p.add_argument('--variant',default='full',help='name in configs/ablations.json')
    p.add_argument('--run-name',default=None,help='unique output name for loss/sensitivity experiments')
    p.add_argument('--variants-file',default='configs/ablations.json')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--batch-per-gpu',type=int,default=2)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resolution',type=int,default=256)
    p.add_argument('--max-train-samples',type=int,default=0,help='debug only; 0 uses the full audited train split')
    p.add_argument('--max-val-samples',type=int,default=0,help='debug only; 0 uses the full source validation split')
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--alpha-boundary',type=float,default=.5)
    p.add_argument('--alpha-sparse',type=float,default=1e-4)
    p.add_argument('--alpha-orth',type=float,default=1e-3)
    p.add_argument('--loss-dice',type=float,default=1.)
    p.add_argument('--loss-bce',type=float,default=1.)
    p.add_argument('--supervise-gate',type=int,choices=(0,1),default=1)
    p.add_argument('--supervise-edge',type=int,choices=(0,1),default=1)
    p.add_argument('--amp',choices=['bf16','fp16','off'],default='bf16')
    p.add_argument('--out',default='runs')
    p.add_argument('--resume',default=None)
    p.add_argument('--cpu',action='store_true',help='only for tiny unit tests')
    p.add_argument('--smoke',action='store_true',
                   help='program-only smoke run: requires --max-train-samples and --max-val-samples, '
                        'may run on a non-AUDITED audit, never for reported results')
    p.add_argument('--allow-unresolved-audit',action='store_true',
                   help='override the AUDITED gate (debug only; recorded in config.json)')
    return p.parse_args()


def setup(cpu=False):
    world=int(os.environ.get('WORLD_SIZE','1'))
    rank=int(os.environ.get('RANK','0'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    device=torch.device('cpu') if cpu else torch.device('cuda',local)
    if not cpu and not torch.cuda.is_available():raise RuntimeError('CUDA required unless --cpu')
    if not cpu:torch.cuda.set_device(local)
    if world>1:dist.init_process_group('gloo' if cpu else 'nccl')
    return rank,world,device


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    # TF32 disabled to keep numerical recipe consistent; slower but traceable.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False


def epoch_lr(ep,base,total):
    if ep<5:return base*(ep+1)/5
    t=(ep-5)/max(1,total-5)
    return 1e-6+(base-1e-6)*(1+math.cos(math.pi*t))/2


def evaluate_val(net,loader,device,amp):
    net.eval(); per_by_domain={} 
    autocast_on=amp!='off' and device.type=='cuda'
    dtype=torch.bfloat16 if amp=='bf16' else torch.float16
    with torch.inference_mode():
        for batch in loader:
            x=batch['image'].to(device,non_blocking=True)
            y=batch['mask'].to(device,non_blocking=True)
            domain=batch['domain'].to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=autocast_on):
                logits=net(x,domain)['logits']
            pred=(logits.float().sigmoid()>=.5).float()
            score=((2*(pred*y).sum((1,2,3))+1e-7)/((pred+y).sum((1,2,3))+1e-7))
            for name, value in zip(batch['dataset'],score.cpu().tolist()):
                per_by_domain.setdefault(name,[]).append(value)
    # Match paper: equal-weight source validation across ISIC17 and ISIC18.
    needed=['ISIC2017','ISIC2018']
    if not all(per_by_domain.get(x) for x in needed):
        raise ValueError(f'Validation lacks ISIC2017 or ISIC2018: { {k:len(v) for k,v in per_by_domain.items()} }')
    macro=float(np.mean([np.mean(per_by_domain[k]) for k in needed]))
    return macro,{k:float(np.mean(v)) for k,v in per_by_domain.items()}


def limit_rows_round_robin(rows, limit, preferred_datasets=None):
    """Deterministic domain-balanced subset for smoke tests only."""
    if not limit or limit >= len(rows):
        return list(rows)
    if limit < 1:
        raise ValueError('sample limit must be >=0')
    from collections import defaultdict
    groups=defaultdict(list)
    for row in rows:
        groups[row['dataset']].append(row)
    preferred=[k for k in (preferred_datasets or []) if k in groups]
    keys=preferred+[k for k in sorted(groups) if k not in preferred]
    chosen=[]; cursor={k:0 for k in keys}
    while len(chosen)<limit:
        progressed=False
        for key in keys:
            if cursor[key] < len(groups[key]):
                chosen.append(groups[key][cursor[key]])
                cursor[key]+=1; progressed=True
                if len(chosen)>=limit: break
        if not progressed: break
    return chosen


def capture_rng():
    return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(d):
    random.setstate(d['py']);np.random.set_state(d['np']);torch.set_rng_state(d['cpu'])
    if d['cuda'] is not None:torch.cuda.set_rng_state(d['cuda'])


def main():
    a=parse();rank,world,device=setup(a.cpu)
    if a.smoke and (a.max_train_samples <= 0 or a.max_val_samples <= 0):
        raise SystemExit('--smoke requires --max-train-samples > 0 and --max-val-samples > 0 '
                         '(a smoke run must never touch the full split)')
    allow_blocked = bool(a.allow_unresolved_audit or a.smoke)
    # DDP seed identical for INITIAL weights, distinct rank-specific stochastic masks.
    seed_everything(a.seed)
    spec=json.loads(Path(a.variants_file).read_text(encoding='utf8'))[a.variant]
    cfg=ModelConfig(**spec)

    audit=load_audit(a.manifests)
    if audit.get('status')!='AUDITED':
        msg=(f'Dataset audit status is {audit.get("status")} with '
             f'{len(audit.get("blocking_issues") or [])} blocking issue(s)')
        if not allow_blocked:
            raise RuntimeError(msg+'; refusing to train (see final_audit.json)')
        print(f'WARNING: {msg}; continuing because '
              f'{"--smoke" if a.smoke else "--allow-unresolved-audit"} was given '
              f'(results must not be reported)',flush=True)

    train_obj=load_split(a.manifests,'train',allow_blocked=allow_blocked)
    val_obj=load_split(a.manifests,'val',allow_blocked=allow_blocked)
    train=list(train_obj['rows']); val=list(val_obj['rows'])
    validate_rows(train,'train'); validate_rows(val,'val')

    stats=check_stats_binding(a.manifests,a.stats)

    train=limit_rows_round_robin(train,a.max_train_samples)
    val=limit_rows_round_robin(val,a.max_val_samples,preferred_datasets=['ISIC2017','ISIC2018'])
    assert train and val, 'train/val must not be empty'
    assert all(r['dataset']!='PH2' for r in train+val)
    assert all(r['dataset']!='ISIC2016' for r in train)
    trainset=LesionDataset(train,train=True,resolution=a.resolution,seed=a.seed,mean=stats['mean'],std=stats['std'])
    valset=LesionDataset(val,train=False,resolution=a.resolution,mean=stats['mean'],std=stats['std'])
    sampler=DistributedSampler(trainset,num_replicas=world,rank=rank,shuffle=True,seed=a.seed,drop_last=True) if world>1 else None
    def worker_seed(worker_id):
        x=a.seed+10000*rank+worker_id
        random.seed(x);np.random.seed(x);torch.manual_seed(x)
    loader=DataLoader(trainset,batch_size=a.batch_per_gpu,shuffle=sampler is None,sampler=sampler,
                      num_workers=a.workers,pin_memory=device.type=='cuda',drop_last=True,
                      worker_init_fn=worker_seed,persistent_workers=False)
    val_loader=DataLoader(valset,batch_size=a.batch_per_gpu,shuffle=False,num_workers=min(2,a.workers),
                          pin_memory=device.type=='cuda') if rank==0 else None
    net=SUSD_BNet(cfg).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=a.weight_decay,betas=(0.9,.999))
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda' and a.amp=='fp16'))
    run=Path(a.out)/(a.run_name or a.variant)/f'seed_{a.seed}'
    if rank==0:run.mkdir(parents=True,exist_ok=True)
    if world>1:dist.barrier()
    start_epoch=0;best=-1.;best_loss=float('inf');best_epoch=-1
    if a.resume:
        ch=torch.load(a.resume,map_location='cpu',weights_only=False)
        if ch['config']!=asdict(cfg):raise ValueError('Resume model config mismatch')
        net.load_state_dict(ch['state']);optimizer.load_state_dict(ch['optimizer'])
        scaler.load_state_dict(ch['scaler']);start_epoch=ch['epoch']+1
        best=ch['best'];best_loss=ch['best_loss'];best_epoch=ch['best_epoch']
        if len(ch['rng_by_rank'])!=world:raise ValueError('World size changed during resume')
        restore_rng(ch['rng_by_rank'][rank])
    if world>1:
        # No SyncBatchNorm: BN uses local B=2 identically in 1-GPU ablations.
        net=nn.parallel.DistributedDataParallel(net,device_ids=[device.index] if device.type=='cuda' else None,
                                                find_unused_parameters=True, broadcast_buffers=False)
    module=net.module if world>1 else net
    info=dict(model=asdict(cfg), args=vars(a), world_size=world,
              effective_batch=a.batch_per_gpu*world*a.accum,
              train_n=len(train),val_n=len(val), stats=stats,
              manifest_dir=str(Path(a.manifests)),
              train_manifest_sha256=hashlib.sha256((Path(a.manifests)/'final_train.json').read_bytes()).hexdigest(),
              audit_status=audit.get('status'),
              smoke_only=bool(a.smoke or a.allow_unresolved_audit),
              config_variant=a.variant)
    if rank==0:(run/'config.json').write_text(json.dumps(info,indent=2,default=str))
    amp_on=a.amp!='off' and device.type=='cuda';dtype=torch.bfloat16 if a.amp=='bf16' else torch.float16
    for ep in range(start_epoch,a.epochs):
        net.train();trainset.set_epoch(ep)
        if sampler:sampler.set_epoch(ep)
        lr=epoch_lr(ep,a.lr,a.epochs)
        for param_group in optimizer.param_groups:param_group['lr']=lr
        total=0.;updates=0; t0=time.time()
        optimizer.zero_grad(set_to_none=True)
        num_batches=len(loader)
        for step,batch in enumerate(loader):
            images=batch['image'].to(device,non_blocking=True)
            masks=batch['mask'].to(device,non_blocking=True)
            domain=batch['domain'].to(device,non_blocking=True)
            do_step=(step+1)%a.accum==0 or step+1==num_batches
            group=min(a.accum,num_batches-((step//a.accum)*a.accum))
            from contextlib import nullcontext
            sync_context=net.no_sync() if world>1 and not do_step else nullcontext()
            with sync_context:
                with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp_on):
                    result=net(images,domain,auxiliary=True)
                    loss,parts=losses(result,masks,sparse_weight=a.alpha_sparse,
                                      orth_weight=a.alpha_orth,boundary_weight=a.alpha_boundary,
                                      dice_weight=a.loss_dice,bce_weight=a.loss_bce,
                                      supervise_gate=bool(a.supervise_gate),supervise_edge=bool(a.supervise_edge))
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch {ep} step {step}')
                scaler.scale(loss/group).backward()
            total+=parts['total']
            if do_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(net.parameters(),max_norm=1.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                updates+=1
        if world>1:dist.barrier()
        if rank==0:
            v,val_by_domain=evaluate_val(module,val_loader,device,a.amp)
            # Tie-breaking: earlier epoch wins; no test used for checkpointing.
            better=v>best+1e-9
            if better:best,best_epoch,best_loss=v,ep,total/max(1,num_batches)
            print(json.dumps(dict(epoch=ep,variant=a.variant,seed=a.seed,train_loss=total/max(1,num_batches),
                                  val_macro_dice=v,val_per_domain=val_by_domain,best_dice=best,lr=lr,updates=updates,seconds=round(time.time()-t0,1))),flush=True)
        if world>1:dist.barrier()
        # Gather per-rank RNG for reproducible restoration.
        rng=capture_rng()
        rng_list=[None]*world
        if world>1:dist.all_gather_object(rng_list,rng)
        else:rng_list=[rng]
        if rank==0:
            payload=dict(state=module.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                         epoch=ep,best=best,best_epoch=best_epoch,best_loss=best_loss,config=asdict(cfg),
                         stats=stats,rng_by_rank=rng_list,train_args=vars(a),audit_status=audit.get('status'))
            torch.save(payload,run/'last.pt')
            if better:torch.save(payload,run/'best.pt')
            needs_header = not (run/'history.csv').exists()
            with open(run/'history.csv','a',newline='') as f:
                writer=csv.writer(f)
                if needs_header:writer.writerow(['epoch','train_loss','val_dice','lr','time_s'])
                writer.writerow([ep,total/max(1,num_batches),v,lr,round(time.time()-t0,2)])
        if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
