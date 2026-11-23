#!/usr/bin/env python3
"""Train-only RGB normalization statistics for SUSD-BNet.

Statistics are computed exclusively from `final_train.json` (ISIC2017 + ISIC2018
training identities after deduplication).  Validation, every test partition,
ISIC2018 internal data and PH2 are never read.

The output is bound to the exact bytes of final_train.json so that training and
evaluation can refuse a stale statistics file.
"""
import argparse, json, hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from susd.data import load_audit, load_split, validate_rows

RESOLUTION = 256  # fixed by the paper / existing training recipe

p = argparse.ArgumentParser()
p.add_argument('--manifests', default='manifests')
p.add_argument('--out', default='manifests/train_stats.json')
p.add_argument('--allow-unresolved-audit', action='store_true',
               help='provisional stats for a BLOCKED audit (debug/smoke only; must be regenerated after review)')
a = p.parse_args()

man = Path(a.manifests)
audit = load_audit(man)
if audit.get('status') != 'AUDITED' and not a.allow_unresolved_audit:
    raise RuntimeError(f'Cannot compute normalization statistics for a {audit.get("status")} audit '
                       '(pass --allow-unresolved-audit for provisional statistics only)')

train = load_split(man, 'train', allow_blocked=bool(a.allow_unresolved_audit))
rows = train['rows']
validate_rows(rows, 'train')
if not rows:
    raise ValueError('No training data')
if any(r['dataset'] == 'PH2' for r in rows):
    raise RuntimeError('PH2 must never be used for normalization statistics')
if any(r['dataset'] == 'ISIC2016' for r in rows):
    raise RuntimeError('ISIC2016 is excluded from the primary protocol')

sm = np.zeros(3, dtype=np.float64)
ss = np.zeros(3, dtype=np.float64)
n = 0
for row in rows:
    with Image.open(row['image']) as im:
        arr = np.asarray(im.convert('RGB').resize((RESOLUTION, RESOLUTION),
                                                  Image.Resampling.BILINEAR), dtype=np.float64) / 255
    sm += arr.sum((0, 1))
    ss += (arr * arr).sum((0, 1))
    n += arr.shape[0] * arr.shape[1]

mean = sm / n
std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-9))
raw = (man / 'final_train.json').read_bytes()

result = {
    'mean': mean.tolist(),
    'std': std.tolist(),
    'n_train': len(rows),
    'train_dataset_counts': {d: sum(1 for r in rows if r['dataset'] == d)
                             for d in sorted({r['dataset'] for r in rows})},
    'image_resolution': [RESOLUTION, RESOLUTION],
    'normalization_method': 'per-channel RGB mean/std, images resized bilinear to 256x256, /255',
    'manifest_sha256': hashlib.sha256(raw).hexdigest(),
    'manifest_path': str((man / 'final_train.json').resolve()),
    'generation_timestamp': datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds'),
    'audit_status_at_generation': audit.get('status'),
    'provisional': audit.get('status') != 'AUDITED',
    'excluded_from_statistics': ['val', 'isic2017_test', 'isic2018_test',
                                 'isic2018_internal_test', 'ph2_test', 'isic2016_test'],
}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(out.name + '.tmp')
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(out)
print(json.dumps(result, indent=2))
