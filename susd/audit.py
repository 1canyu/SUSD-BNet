"""Dataset audit library for SUSD-BNet.

Implements the *final* preparation protocol:

  * exact image identity from the read-only SQLite hash cache (SHA256 + Pixel SHA256);
  * split conflict resolution with priority Test > Validation > Train;
  * latest-year mask selection (ISIC2018 > ISIC2017) for training identities only;
  * mask integrity validation (no resizing, no invented thresholds);
  * near-duplicate adjudication that never merges transitively and never
    deletes on perceptual distance alone.

The library is pure read-only with respect to raw images, masks and the hash
cache.  It never recomputes a hash that is already cached.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DATASETS = ('ISIC2016', 'ISIC2017', 'ISIC2018')
PRIMARY_DATASETS = ('ISIC2017', 'ISIC2018')
OFFICIAL_SPLITS = ('train', 'val', 'test')
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
HASH_VERSION = 2

# Near-duplicate triage thresholds.  The paper defines no perceptual threshold;
# these are *evidence* thresholds used only to separate decidable cases from
# cases that must go to human review.  They are not deletion rules by themselves.
NEAR_DECISIVE_SSIM = 0.995      # same photograph, resized/recompressed
NEAR_UNCERTAIN_SSIM = 0.900     # visually similar, needs human confirmation

# Foreground sanity band used ONLY to raise WARNING (never to delete by itself).
MASK_FG_WARN_LOW = 0.005
MASK_FG_WARN_HIGH = 0.995


# --------------------------------------------------------------------------
# naming / priority
# --------------------------------------------------------------------------

def manifest_split(dataset: str, official_split: str) -> str:
    if dataset == 'PH2':
        return 'ph2_test'
    if official_split == 'test':
        return f'{dataset.lower()}_test'
    return official_split


def split_priority(dataset: str, official_split: str) -> int:
    """Test > Validation > Train.  PH2 is an independent external test."""
    if dataset == 'PH2':
        return 6
    return {'test': 4, 'val': 3, 'train': 2}[official_split]


def is_primary(dataset: str) -> bool:
    return dataset in PRIMARY_DATASETS or dataset == 'PH2'


# --------------------------------------------------------------------------
# inventory
# --------------------------------------------------------------------------

def build_inventory(data_root: Path) -> list[dict]:
    data_root = Path(data_root)
    recs: list[dict] = []

    for ds in DATASETS:
        for sp in OFFICIAL_SPLITS:
            folder = data_root / ds / f'{sp}_images'
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in IMG_EXT:
                    continue
                recs.append({
                    'id': p.stem,
                    'image': str(p.resolve()),
                    'dataset': ds,
                    'domain': ds,
                    'official_split': sp,
                    'split': manifest_split(ds, sp),
                    'source_dataset': ds,
                    'original_split': sp,
                })

    ph2_root = data_root / 'PH2' / 'PH2 Dataset images'
    if ph2_root.is_dir():
        for p in sorted(ph2_root.glob('*/*_Dermoscopic_Image/*')):
            if p.suffix.lower() not in IMG_EXT:
                continue
            recs.append({
                'id': p.stem,
                'image': str(p.resolve()),
                'dataset': 'PH2',
                'domain': 'PH2',
                'official_split': 'test',
                'split': 'ph2_test',
                'source_dataset': 'PH2',
                'original_split': 'test',
            })

    return recs


def mask_path_for(rec: dict, data_root: Path) -> Path:
    p = Path(rec['image'])
    if rec['dataset'] == 'PH2':
        # .../IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp -> .../IMDxxx_lesion/IMDxxx_lesion.bmp
        return p.parent.parent / f'{p.stem}_lesion' / f'{p.stem}_lesion.bmp'
    root = Path(data_root) / rec['dataset'] / f"{rec['official_split']}_labels"
    suffix = '_Segmentation.png' if rec['dataset'] == 'ISIC2016' else '_segmentation.png'
    return root / f'{p.stem}{suffix}'


# --------------------------------------------------------------------------
# read-only hash cache
# --------------------------------------------------------------------------

def load_hash_cache(cache_path: Path) -> dict[str, dict]:
    """Open the SQLite cache strictly read-only.  Never creates or mutates it."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f'hash cache missing: {cache_path}')
    uri = f'file:{cache_path}?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    try:
        out = {}
        for row in con.execute(
                'SELECT path,size,mtime_ns,ctime_ns,inode,device,sha256,pixel_sha256,'
                'dhash,version FROM hashes'):
            out[row[0]] = {
                'size': row[1], 'mtime_ns': row[2], 'ctime_ns': row[3],
                'inode': row[4], 'device': row[5],
                'sha256': row[6], 'pixel_sha256': row[7],
                'dhash': None if row[8] in (None, '') else int(row[8]),
                'version': row[9],
            }
        return out
    finally:
        con.close()


def file_signature(path: str) -> tuple:
    st = os.stat(path)
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


def attach_hashes(recs: list[dict], cache: dict[str, dict]):
    """Attach cached hashes.  Returns (missing, stale) path lists; never rehashes."""
    missing, stale = [], []
    for r in recs:
        c = cache.get(r['image'])
        if c is None:
            r['sha256'] = r['pixel_sha256'] = None
            r['dhash'] = None
            r['hash_state'] = 'MISSING_CACHE'
            missing.append(r['image'])
            continue
        sig = file_signature(r['image'])
        if (c['size'], c['mtime_ns'], c['ctime_ns'], c['inode'], c['device']) != sig:
            r['sha256'] = r['pixel_sha256'] = None
            r['dhash'] = None
            r['hash_state'] = 'STALE_CACHE'
            stale.append(r['image'])
            continue
        if c['version'] != HASH_VERSION or not c['sha256'] or not c['pixel_sha256']:
            r['sha256'] = r['pixel_sha256'] = None
            r['dhash'] = None
            r['hash_state'] = 'INCOMPLETE_CACHE'
            missing.append(r['image'])
            continue
        r['sha256'] = c['sha256']
        r['pixel_sha256'] = c['pixel_sha256']
        r['dhash'] = c['dhash']
        r['hash_state'] = 'CACHED'
    return missing, stale


# --------------------------------------------------------------------------
# exact identity grouping (union of equal SHA256 and equal Pixel SHA256)
# --------------------------------------------------------------------------

def build_exact_groups(recs: list[dict]) -> list[list[int]]:
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    seen = defaultdict(list)
    for i, r in enumerate(recs):
        for key in (r['sha256'], r['pixel_sha256']):
            if key is None:
                continue
            for j in seen[key]:
                union(i, j)
            seen[key].append(i)

    groups = defaultdict(list)
    for i in range(len(recs)):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=lambda g: min(g))


def group_key(members: list[dict]) -> str:
    keys = set()
    for m in members:
        if m.get('sha256'):
            keys.add(m['sha256'])
        if m.get('pixel_sha256'):
            keys.add(m['pixel_sha256'])
    return 'G' + min(keys)[:16] if keys else 'G_UNHASHED'


# --------------------------------------------------------------------------
# mask integrity
# --------------------------------------------------------------------------

def check_mask(mask_path: Path, image_path: Path) -> dict:
    """Validate one mask at native resolution.  Never resizes."""
    out = {
        'mask_exists': False, 'mask_decodable': False,
        'mask_width': None, 'mask_height': None,
        'image_width': None, 'image_height': None,
        'foreground_pixel_count': None, 'background_pixel_count': None,
        'foreground_ratio': None, 'unique_pixel_values': None,
        'size_match': None, 'pixel_value_valid': None,
        'foreground_valid': None, 'mask_status': 'MISSING',
        'mask_notes': '',
    }
    try:
        with Image.open(image_path) as im:
            out['image_width'], out['image_height'] = im.size
    except Exception as exc:  # pragma: no cover - corrupt input
        out['mask_notes'] = f'image_decode_error:{type(exc).__name__}'
        out['mask_status'] = 'INVALID'
        return out

    mp = Path(mask_path)
    if not mp.is_file():
        out['mask_notes'] = 'file_not_found'
        return out

    out['mask_exists'] = True
    try:
        with Image.open(mp) as im:
            out['mask_width'], out['mask_height'] = im.size
            arr = np.asarray(im.convert('L'))
        out['mask_decodable'] = True
    except Exception as exc:
        out['mask_notes'] = f'mask_decode_error:{type(exc).__name__}'
        out['mask_status'] = 'INVALID'
        return out

    out['size_match'] = (out['mask_width'], out['mask_height']) == (out['image_width'], out['image_height'])

    # O(n) binary test; np.bincount would cast the whole mask to intp and is far slower.
    non_binary = int(np.count_nonzero((arr != 0) & (arr != 255)))
    out['pixel_value_valid'] = non_binary == 0
    if non_binary == 0:
        present = [v for v in ('0', '255') if (arr == int(v)).any()]
        out['unique_pixel_values'] = ','.join(present)
    else:
        vals = np.unique(arr)
        out['unique_pixel_values'] = ','.join(str(int(v)) for v in vals[:8]) + ('...' if len(vals) > 8 else '')

    fg = int(np.count_nonzero(arr > 127))
    total = int(arr.size)
    out['foreground_pixel_count'] = fg
    out['background_pixel_count'] = total - fg
    out['foreground_ratio'] = round(fg / max(total, 1), 6)
    out['foreground_valid'] = bool(0 < fg < total)

    if not out['size_match']:
        out['mask_status'] = 'INVALID'
        out['mask_notes'] = 'size_mismatch'
    elif not out['pixel_value_valid']:
        out['mask_status'] = 'INVALID'
        out['mask_notes'] = 'non_binary_pixel_values'
    elif fg == 0:
        out['mask_status'] = 'INVALID'
        out['mask_notes'] = 'empty_mask'
    elif fg == total:
        out['mask_status'] = 'INVALID'
        out['mask_notes'] = 'all_foreground_mask'
    elif out['foreground_ratio'] < MASK_FG_WARN_LOW:
        out['mask_status'] = 'WARNING'
        out['mask_notes'] = 'very_small_foreground'
    elif out['foreground_ratio'] > MASK_FG_WARN_HIGH:
        out['mask_status'] = 'WARNING'
        out['mask_notes'] = 'very_large_foreground'
    else:
        out['mask_status'] = 'VALID'
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def masks_consistent(path_a: Path, path_b: Path):
    """Compare two masks at native resolution.

    Returns (status, note).  status in {CONSISTENT, INCONSISTENT,
    NOT_COMPARABLE}.  Never resizes to force a comparison.
    """
    try:
        with Image.open(path_a) as a, Image.open(path_b) as b:
            if a.size != b.size:
                return 'NOT_COMPARABLE', f'size {a.size} vs {b.size}'
            aa = np.asarray(a.convert('L')) > 127
            bb = np.asarray(b.convert('L')) > 127
    except Exception as exc:
        return 'NOT_COMPARABLE', f'decode_error:{type(exc).__name__}'
    diff = int(np.count_nonzero(aa != bb))
    if diff == 0:
        return 'CONSISTENT', 'identical_binary_pixels'
    return 'INCONSISTENT', f'{diff}_pixels_differ'


# --------------------------------------------------------------------------
# near-duplicate evidence
# --------------------------------------------------------------------------

def _thumb(path: str, size: int = 320):
    with Image.open(path) as im:
        w, h = im.size
        g = np.asarray(im.convert('L').resize((size, size), Image.Resampling.BILINEAR),
                       dtype=np.float32)
    return g, w, h


def near_evidence(path_a: str, path_b: str) -> dict:
    from skimage.metrics import structural_similarity as ssim
    ga, wa, ha = _thumb(path_a)
    gb, wb, hb = _thumb(path_b)
    s = float(ssim(ga, gb, data_range=255.0))
    na = (ga - ga.mean()) / (ga.std() + 1e-9)
    nb = (gb - gb.mean()) / (gb.std() + 1e-9)
    ncc = float((na * nb).mean())
    ar = (wa / ha) / (wb / hb)
    return {'ssim': round(s, 5), 'ncc': round(ncc, 5),
            'aspect_ratio_ratio': round(ar, 4),
            'image_a_size': f'{wa}x{ha}', 'image_b_size': f'{wb}x{hb}'}
