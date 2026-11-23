"""Dataset and manifest utilities; PH2 never enters training or validation.

Protocol v3: training and evaluation read the audited per-split manifests
(`final_train.json`, `final_val.json`, `final_test_*.json`) produced by
`scripts/prepare_data.py`.  The unified `final_manifest.json` is still accepted
for backward compatibility.
"""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

IMAGE_EXT = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
DOMAINS = {'ISIC2016':0, 'ISIC2017':1, 'ISIC2018':2}

FINAL_SPLIT_FILES = {
    'train': 'final_train.json',
    'val': 'final_val.json',
    'isic2016_test': 'final_test_isic2016.json',
    'isic2017_test': 'final_test_isic2017.json',
    'isic2018_test': 'final_test_isic2018.json',
    'ph2_test': 'final_test_ph2.json',
}

ACCEPTED_AUDIT_STATUS = {'AUDITED'}
MASK_STATUS_OK = {'VALID', 'WARNING'}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


# --------------------------------------------------------------------------
# legacy unified manifest (v2)
# --------------------------------------------------------------------------
def read_manifest(path):
    m = _read_json(path)
    if m.get('status') != 'AUDITED':
        raise RuntimeError('Manifest not AUDITED: run prepare_data.py and resolve cross-split duplicates')
    return m


# --------------------------------------------------------------------------
# protocol v3 audited manifests
# --------------------------------------------------------------------------
def load_audit(manifests_dir='manifests'):
    p = Path(manifests_dir) / 'final_audit.json'
    if not p.is_file():
        raise FileNotFoundError(f'final_audit.json missing in {manifests_dir}: run scripts/prepare_data.py first')
    return _read_json(p)


def require_audited(manifests_dir='manifests', allow_blocked=False, context='use'):
    """Hard gate: never train/evaluate on a dataset whose audit is not AUDITED."""
    audit = load_audit(manifests_dir)
    status = audit.get('status')
    if status not in ACCEPTED_AUDIT_STATUS and not allow_blocked:
        blockers = audit.get('blocking_issues') or []
        detail = '; '.join(f"{b['item']}: {b['detail']}" for b in blockers[:5])
        raise RuntimeError(
            f'Refusing to {context}: dataset audit status is {status!r} (requires AUDITED). '
            f'Blocking issues: {detail or "see final_audit.json"}. '
            'Pass --allow-unresolved-audit only for a debug/smoke run, never for reported results.')
    return audit


def load_split(manifests_dir, split, allow_blocked=False):
    if split not in FINAL_SPLIT_FILES:
        raise ValueError(f'unknown split {split!r}; expected one of {sorted(FINAL_SPLIT_FILES)}')
    p = Path(manifests_dir) / FINAL_SPLIT_FILES[split]
    obj = _read_json(p)
    if split != 'isic2016_test':
        require_audited(manifests_dir, allow_blocked=allow_blocked, context=f'load split {split}')
        status = obj.get('status')
        if status == 'SUPPLEMENTARY_NOT_PRIMARY':
            raise RuntimeError(f'{p} is supplementary and cannot be used as {split}')
    if 'rows' not in obj:
        raise RuntimeError(f'{p} has no "rows" list')
    return obj


def validate_rows(rows, split, allow_warning_masks=True):
    """Structural + protocol checks on a manifest row list."""
    if not rows:
        raise RuntimeError(f'{split} manifest is empty')
    ok_status = MASK_STATUS_OK if allow_warning_masks else {'VALID'}
    for r in rows:
        for key in ('id', 'image', 'mask', 'dataset', 'domain', 'split'):
            if key not in r:
                raise RuntimeError(f'{split} row missing field {key!r}: {r.get("id")}')
        if not Path(r['image']).is_file():
            raise FileNotFoundError(f'{split} image missing: {r["image"]}')
        if not Path(r['mask']).is_file():
            raise FileNotFoundError(f'{split} mask missing: {r["mask"]}')
        if r.get('mask_status') not in ok_status:
            raise RuntimeError(f'{split} row {r["id"]} has unusable mask_status={r.get("mask_status")!r}')
        if split == 'train':
            if r['dataset'] == 'PH2':
                raise RuntimeError(f'PH2 row in training manifest: {r["id"]}')
            if r['dataset'] == 'ISIC2016':
                raise RuntimeError(f'ISIC2016 row in primary training manifest: {r["id"]}')
        if split == 'val':
            if r['dataset'] == 'PH2':
                raise RuntimeError(f'PH2 row in validation manifest: {r["id"]}')
            if r.get('official_split') not in (None, 'val'):
                raise RuntimeError(f'test row in validation manifest: {r["id"]}')
    return True


def load_train_val(manifests_dir='manifests', allow_blocked=False):
    audit = require_audited(manifests_dir, allow_blocked=allow_blocked, context='train')
    train = load_split(manifests_dir, 'train', allow_blocked=allow_blocked)
    val = load_split(manifests_dir, 'val', allow_blocked=allow_blocked)
    validate_rows(train['rows'], 'train')
    validate_rows(val['rows'], 'val')
    return train, val, audit


def load_test_split(manifests_dir, split, allow_blocked=False):
    obj = load_split(manifests_dir, split, allow_blocked=allow_blocked)
    validate_rows(obj['rows'], split)
    return obj


def train_stats_path(manifests_dir='manifests'):
    return Path(manifests_dir) / 'train_stats.json'


def check_stats_binding(manifests_dir='manifests', stats_path=None):
    """train_stats.json must be bound to the exact final_train.json bytes."""
    import hashlib
    man = Path(manifests_dir)
    stats_path = Path(stats_path) if stats_path else train_stats_path(man)
    if not stats_path.is_file():
        raise FileNotFoundError(f'{stats_path} missing: run scripts/compute_stats.py')
    stats = _read_json(stats_path)
    train_bytes = (man / 'final_train.json').read_bytes()
    want = hashlib.sha256(train_bytes).hexdigest()
    got = stats.get('manifest_sha256')
    if got != want:
        raise RuntimeError(
            'train_stats.json is not bound to the current final_train.json '
            f'(stats={got}, manifest={want}). Re-run scripts/compute_stats.py.')
    train = _read_json(man / 'final_train.json')
    if stats.get('n_train') != len(train['rows']):
        raise RuntimeError(
            f"train_stats n_train={stats.get('n_train')} != final_train rows={len(train['rows'])}")
    return stats


class LesionDataset(Dataset):
    def __init__(self, entries, train=False, resolution=256, seed=0, mean=None, std=None):
        self.entries = list(entries)
        self.train = train; self.size = resolution; self.seed = seed; self.epoch = 0
        self.mean = np.array(mean or [0.485,0.456,0.406],dtype=np.float32).reshape(1,1,3)
        self.std = np.array(std or [0.229,0.224,0.225],dtype=np.float32).reshape(1,1,3)
        missing = [e['image'] for e in self.entries if not Path(e['image']).is_file()]
        missing += [e['mask'] for e in self.entries if not Path(e['mask']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} dataset files missing, e.g. {missing[:3]}')

    def __len__(self): return len(self.entries)
    def set_epoch(self, epoch): self.epoch = epoch

    def __getitem__(self, idx):
        row = self.entries[idx]
        with Image.open(row['image']) as im: image = im.convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR)
        with Image.open(row['mask']) as im: mask = im.convert('L').resize((self.size,self.size),Image.Resampling.NEAREST)
        # RNG stateless by (seed, epoch, idx), reproducible across workers and ranks.
        rng = random.Random(self.seed + 104729*self.epoch + idx)
        if self.train:
            if rng.random()<0.5: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT); mask=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if rng.random()<0.5: image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM); mask=mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if rng.random()<0.5:
                k=rng.choice([1,2,3]); image=image.rotate(90*k); mask=mask.rotate(90*k)
            image=ImageEnhance.Brightness(image).enhance(rng.uniform(.85,1.15))
            image=ImageEnhance.Contrast(image).enhance(rng.uniform(.85,1.15))
            if rng.random()<0.5:
                arr = np.asarray(image,dtype=np.float32)/255
                arr = np.clip(arr + np.array([rng.uniform(-.05,.05) for _ in range(3)]).reshape(1,1,3),0,1)
                image = Image.fromarray(np.uint8(np.round(arr*255)))
        x=(np.asarray(image,dtype=np.float32)/255-self.mean)/self.std
        y=(np.asarray(mask,dtype=np.float32)>=127.5).astype(np.float32)
        return {'image':torch.from_numpy(x.transpose(2,0,1).copy()),
                'mask':torch.from_numpy(y[None].copy()),
                'domain':torch.tensor(DOMAINS.get(row['domain'],0),dtype=torch.long),
                'id':row['id'], 'dataset':row['dataset']}


def boundary_band(masks: torch.Tensor, radius: int=2) -> torch.Tensor:
    k=2*radius+1
    dilation=torch.nn.functional.max_pool2d(masks,k,1,radius)
    erosion=1-torch.nn.functional.max_pool2d(1-masks,k,1,radius)
    return (dilation-erosion).clamp(0,1)


def losses(out: dict, masks: torch.Tensor, *, sparse_weight=1e-4, orth_weight=1e-3,
           boundary_weight=.5, kappa=.5, dice_weight=1., bce_weight=1.,
           supervise_gate=True, supervise_edge=True, boundary_radius=2):
    import torch.nn.functional as F
    logits=out['logits']; p=torch.sigmoid(logits.float()); y=masks.float()
    d=1-(2*(p*y).sum((1,2,3))+1e-5)/((p+y).sum((1,2,3))+1e-5)
    bce=F.binary_cross_entropy_with_logits(logits.float(),y)
    region=dice_weight*d.mean()+bce_weight*bce
    bd=logits.new_zeros(())
    if boundary_weight and out.get('gates'):
        full=boundary_band(y,boundary_radius)
        # Probability-BCE is not autocast-safe; the boundary term is computed in FP32,
        # consistent with the paper's "critical computations forced to FP32" rule.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            for gate,edge in zip(out['gates'],out['edges']):
                # Max pooling a full-resolution boundary to preserve thin contours.
                target=F.adaptive_max_pool2d(full,gate.shape[-2:])
                if supervise_gate: bd = bd + F.binary_cross_entropy(gate.float().clamp(1e-6,1-1e-6),target)
                if supervise_edge: bd = bd + kappa*F.binary_cross_entropy(edge.float().clamp(1e-6,1-1e-6),target)
            bd=bd/len(out['gates'])
    total=region+sparse_weight*out['sparse']+orth_weight*out['orth']+boundary_weight*bd
    return total, {'total':float(total.detach()),'dice_loss':float(d.mean().detach()),
                   'bce':float(bce.detach()),'boundary':float(bd.detach()),
                   'sparse':float(out['sparse'].detach()),'orth':float(out['orth'].detach())}
