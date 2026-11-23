#!/usr/bin/env python3
"""SUSD-BNet final dataset preparation — protocol v3.

Produces the audited manifests and audit artefacts required for the paper:

    exact_duplicate_decisions.csv
    split_conflict_report.csv
    mask_selection_report.csv
    near_review_final.csv
    final_train.json / final_val.json
    final_test_isic2016.json / final_test_isic2017.json
    final_test_isic2018.json / final_test_ph2.json
    final_manifest.json
    final_audit.json
    ../SAFE_TO_DELETE.md

Rules enforced here:
  * hashes are only ever read from the read-only SQLite cache (never recomputed);
  * exact identity = equal SHA256 OR equal decoded-pixel SHA256;
  * split priority Test > Validation > Train;
  * PH2 is an external zero-shot test and never enters train/val;
  * ISIC2016 is excluded from the primary protocol (supplementary test only);
  * training masks prefer ISIC2018 over ISIC2017, with recorded fallback;
  * near-duplicates are never merged transitively and never deleted on
    perceptual distance alone: only decisive same-photograph evidence is acted on.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from susd.audit import (  # noqa: E402
    NEAR_DECISIVE_SSIM, NEAR_UNCERTAIN_SSIM,
    attach_hashes, build_exact_groups, build_inventory, check_mask,
    group_key, is_primary, load_hash_cache, mask_path_for, masks_consistent,
    near_evidence, sha256_file, split_priority,
)

SPLIT_FILES = {
    'train': 'final_train.json',
    'val': 'final_val.json',
    'isic2016_test': 'final_test_isic2016.json',
    'isic2017_test': 'final_test_isic2017.json',
    'isic2018_test': 'final_test_isic2018.json',
    'ph2_test': 'final_test_ph2.json',
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf8')
    tmp.replace(path)


def log(msg):
    print(f'[prepare] {msg}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default='../data')
    ap.add_argument('--manifests', default='manifests')
    ap.add_argument('--cache', default='manifests/image_hash_cache.sqlite3')
    ap.add_argument('--near-legacy', default='manifests/merged_audited.near_candidates.csv')
    ap.add_argument('--near-review-final', default=None,
                    help='optional human-edited near_review_final.csv (overrides auto decisions)')
    ap.add_argument('--skip-near', action='store_true', help='debug only: skip near-duplicate stage')
    ap.add_argument('--no-write', action='store_true', help='dry run: compute but do not write files')
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.data_root).resolve()
    man = Path(args.manifests).resolve()
    man.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. inventory + cached hashes
    # ------------------------------------------------------------------
    log(f'Stage 1: inventory ({root})')
    recs = build_inventory(root)
    counts_raw = Counter((r['dataset'], r['official_split']) for r in recs)
    log(f'  images={len(recs)}')

    log('Stage 2: loading read-only hash cache')
    cache = load_hash_cache(Path(args.cache).resolve())
    missing_hash, stale_hash = attach_hashes(recs, cache)
    log(f'  cache_rows={len(cache)} missing={len(missing_hash)} stale={len(stale_hash)}')

    # ------------------------------------------------------------------
    # 3. mask integrity (native resolution)
    # ------------------------------------------------------------------
    log('Stage 3: mask integrity validation')
    for i, r in enumerate(recs, 1):
        mp = mask_path_for(r, root)
        r['mask'] = str(mp)
        mc = check_mask(mp, Path(r['image']))
        r.update(mc)
        r['mask_sha256'] = None
        if mc['mask_exists'] and mc['mask_decodable']:
            try:
                r['mask_sha256'] = sha256_file(mp)
            except Exception:
                r['mask_sha256'] = None
        if i % 1000 == 0:
            log(f'  masks {i}/{len(recs)}')
    mask_status_all = Counter(r['mask_status'] for r in recs)
    log(f'  mask status: {dict(mask_status_all)}')

    # ------------------------------------------------------------------
    # 4. exact identity groups
    # ------------------------------------------------------------------
    log('Stage 4: exact identity grouping (SHA256 + Pixel SHA256)')
    groups = build_exact_groups(recs)
    multi = [g for g in groups if len(g) > 1]
    for g in groups:
        gid = group_key([recs[i] for i in g])
        for i in g:
            recs[i]['group_id'] = gid
            recs[i]['group_size'] = len(g)
    log(f'  identities={len(groups)} multi_member_groups={len(multi)}')

    # default per-record state
    for r in recs:
        r.update({
            'final_status': 'excluded', 'exclusion_stage': None, 'exclusion_reason': None,
            'canonical_image_id': None, 'selected_mask_path': None,
            'selected_mask_dataset': None, 'selected_mask_sha256': None,
            'mask_selection_reason': None, 'fallback_reason': None,
            'final_mask_status': None, 'supplementary_included': False,
        })

    # ------------------------------------------------------------------
    # 5. split conflict resolution (Test > Validation > Train)
    # ------------------------------------------------------------------
    log('Stage 5: split conflict resolution')
    group_meta = {}
    for g in groups:
        members = [recs[i] for i in g]
        gid = members[0]['group_id']
        usable = [m for m in members if m['hash_state'] == 'CACHED']
        primary = [m for m in usable if is_primary(m['dataset'])]
        supplementary = [m for m in members if m['dataset'] == 'ISIC2016']

        tests = [m for m in primary if m['official_split'] == 'test']
        vals = [m for m in primary if m['official_split'] == 'val']
        trains = [m for m in primary if m['official_split'] == 'train']

        if tests:
            keep = list(tests)
        elif vals:
            keep = list(vals)
        elif trains:
            keep = [min(trains, key=lambda m: (0 if m['dataset'] == 'ISIC2018' else 1, m['id']))]
        else:
            keep = []
        keep_ids = {id(m) for m in keep}

        for m in members:
            m['canonical_image_id'] = keep[0]['id'] if keep else members[0]['id']
        for m in members:
            if m['hash_state'] != 'CACHED':
                m['exclusion_stage'] = 'hash'
                m['exclusion_reason'] = f"no_usable_cached_hash:{m['hash_state']}"
        for m in supplementary:
            if m['hash_state'] != 'CACHED':
                continue
            m['exclusion_stage'] = 'protocol'
            m['exclusion_reason'] = 'isic2016_supplementary_excluded_from_primary_protocol'
            m['supplementary_included'] = (m['official_split'] == 'test')
        for m in primary:
            if id(m) in keep_ids:
                m['final_status'] = 'included'
            else:
                m['exclusion_stage'] = 'exact_duplicate'
                win = keep[0] if keep else None
                if win is not None:
                    if win['official_split'] == 'test' and m['official_split'] == 'train':
                        m['exclusion_reason'] = f'train_vs_test_exact_duplicate_of:{win["dataset"]}'
                    elif win['official_split'] == 'test' and m['official_split'] == 'val':
                        m['exclusion_reason'] = f'val_vs_test_exact_duplicate_of:{win["dataset"]}'
                    elif win['official_split'] == 'val' and m['official_split'] == 'train':
                        m['exclusion_reason'] = f'train_vs_val_exact_duplicate_of:{win["dataset"]}'
                    elif win['official_split'] == 'train':
                        m['exclusion_reason'] = f'train_cross_dataset_exact_duplicate_of:{win["dataset"]}'
                    else:
                        m['exclusion_reason'] = f'exact_duplicate_of:{win["dataset"]}/{win["official_split"]}'
        group_meta[gid] = {'group_id': gid, 'members': members, 'keep': keep,
                           'tests': tests, 'supplementary': supplementary}

    # ------------------------------------------------------------------
    # 6. near-duplicate adjudication (no transitive merge)
    # ------------------------------------------------------------------
    log('Stage 6: near-duplicate adjudication')
    path2rec = {r['image']: r for r in recs}
    near_rows = []
    legacy_path = Path(args.near_legacy).resolve()
    overrides = {}
    NEAR_ALLOWED = {'exact_same_image', 'resized_or_recompressed_same_image',
                    'same_lesion_different_image', 'different_image', 'uncertain'}
    if args.near_review_final:
        for z in csv.DictReader(open(args.near_review_final, encoding='utf-8-sig')):
            d = (z.get('final_decision') or '').strip()
            if not d or d.upper() == 'TODO':
                continue  # un-reviewed row: leave the automatic decision untouched
            if d not in NEAR_ALLOWED:
                raise ValueError(f"{args.near_review_final}: invalid final_decision {d!r} for "
                                 f"{z.get('image_a')} / {z.get('image_b')}; expected one of {sorted(NEAR_ALLOWED)}")
            z['final_decision'] = d
            overrides[(z['image_a'], z['image_b'])] = z

    if legacy_path.is_file() and not args.skip_near:
        legacy = list(csv.DictReader(open(legacy_path, encoding='utf-8-sig')))
        log(f'  legacy candidates={len(legacy)}')
        for k, z in enumerate(legacy, 1):
            a, b = z['image_a'], z['image_b']
            ra, rb = path2rec.get(a), path2rec.get(b)
            if ra is None or rb is None:
                near_rows.append(dict(
                    pair_id=f'P{k:05d}', image_a=a, image_b=b, dataset_a='', dataset_b='',
                    split_a='', split_b='', original_hamming_distance=z.get('hamming_distance', ''),
                    legacy_decision=z.get('decision', ''), final_decision='unresolved_missing_record',
                    review_status='needs_human_review', review_evidence='image_not_in_inventory',
                    cross_split_conflict='False', resolution='retain_both', exclusion_reason=''))
                continue
            ga, gb = ra['group_id'], rb['group_id']
            ev = near_evidence(a, b)
            ov = overrides.get((a, b)) or overrides.get((b, a))

            if ra['sha256'] and ra['sha256'] == rb['sha256']:
                decision, review, evidence = 'exact_same_image', 'auto_evidence_based', 'sha256_equal'
            elif ra['pixel_sha256'] and ra['pixel_sha256'] == rb['pixel_sha256']:
                decision, review, evidence = 'exact_same_image', 'auto_evidence_based', 'pixel_sha256_equal'
            elif ev['ssim'] >= NEAR_DECISIVE_SSIM and 0.99 <= ev['aspect_ratio_ratio'] <= 1.01:
                decision = 'resized_or_recompressed_same_image'
                review = 'auto_evidence_based'
                evidence = f"ssim={ev['ssim']};ar_ratio={ev['aspect_ratio_ratio']}"
            elif ev['ssim'] >= NEAR_UNCERTAIN_SSIM:
                decision, review = 'uncertain', 'needs_human_review'
                evidence = f"ssim={ev['ssim']};ar_ratio={ev['aspect_ratio_ratio']};ncc={ev['ncc']}"
            elif ev['ssim'] >= 0.75:
                decision, review = 'same_lesion_different_image', 'auto_inferred_no_lesion_metadata'
                evidence = f"ssim={ev['ssim']};ar_ratio={ev['aspect_ratio_ratio']}"
            else:
                decision, review = 'different_image', 'auto_evidence_based'
                evidence = f"ssim={ev['ssim']}"
            if ov and ov.get('final_decision'):
                decision = ov['final_decision']
                reviewer = (ov.get('reviewer') or 'unspecified').strip()
                # Recorded honestly: who adjudicated, and on what evidence.
                review = f'adjudicated:{reviewer}'
                evidence = ';'.join(x for x in (
                    evidence, 'adjudication=' + (ov.get('review_evidence') or '')) if x)

            ma, mb = group_meta.get(ga), group_meta.get(gb)
            ka = (ma or {}).get('keep', [])
            kb = (mb or {}).get('keep', [])
            # Only groups that still have a retained member may participate: an identity
            # already removed by an earlier decision must not win a later pair.
            ia = [m for m in ka if m['final_status'] == 'included']
            ib = [m for m in kb if m['final_status'] == 'included']
            pa = max([split_priority(m['dataset'], m['official_split']) for m in ia], default=0)
            pb = max([split_priority(m['dataset'], m['official_split']) for m in ib], default=0)
            cross = bool(ia and ib and pa != pb)

            resolution, excl_reason = 'retain_both', ''
            if not (ia and ib):
                resolution = 'already_excluded_elsewhere'
            elif decision in ('exact_same_image', 'resized_or_recompressed_same_image') and ga != gb:
                if pa > pb and kb:
                    for m in kb:
                        if m['final_status'] == 'included':
                            m['final_status'] = 'excluded'
                            m['exclusion_stage'] = 'near_duplicate'
                            m['exclusion_reason'] = (f'near_duplicate_of_{ka[0]["dataset"]}_'
                                                     f'{ka[0]["official_split"]}')
                    resolution, excl_reason = f'exclude_lower_priority_group_{gb}', f'near_duplicate_of_{ga}'
                elif pb > pa and ka:
                    for m in ka:
                        if m['final_status'] == 'included':
                            m['final_status'] = 'excluded'
                            m['exclusion_stage'] = 'near_duplicate'
                            m['exclusion_reason'] = (f'near_duplicate_of_{kb[0]["dataset"]}_'
                                                     f'{kb[0]["official_split"]}')
                    resolution, excl_reason = f'exclude_lower_priority_group_{ga}', f'near_duplicate_of_{gb}'
                else:
                    resolution = 'retain_both_equal_priority_recorded'

            near_rows.append({
                'pair_id': f'P{k:05d}', 'image_a': a, 'image_b': b,
                'dataset_a': ra['dataset'], 'dataset_b': rb['dataset'],
                'split_a': ra['split'], 'split_b': rb['split'],
                'original_hamming_distance': z.get('hamming_distance', ''),
                'legacy_decision': z.get('decision', ''),
                'final_decision': decision, 'review_status': review,
                'review_evidence': evidence, 'cross_split_conflict': str(cross),
                'resolution': resolution, 'exclusion_reason': excl_reason,
                'ssim': ev['ssim'], 'ncc': ev['ncc'], 'aspect_ratio_ratio': ev['aspect_ratio_ratio'],
                'image_a_size': ev['image_a_size'], 'image_b_size': ev['image_b_size'],
                'group_a': ga, 'group_b': gb, 'priority_a': pa, 'priority_b': pb,
            })
            if k % 500 == 0:
                log(f'  near pairs {k}/{len(legacy)}')
    else:
        log('  near stage skipped or legacy CSV absent')

    near_counts = Counter(r['final_decision'] for r in near_rows)
    log(f'  near decisions: {dict(near_counts)}')

    # ------------------------------------------------------------------
    # 7. mask selection (training: ISIC2018 > ISIC2017) + cross-version compare
    # ------------------------------------------------------------------
    log('Stage 7: mask selection and cross-version comparison')

    def version_rep(meta, version):
        members = [m for m in meta['members'] if m['dataset'] == version]
        if not members:
            return None
        members.sort(key=lambda m: (0 if m['final_status'] == 'included' else 1,
                                    0 if m['mask_status'] in ('VALID', 'WARNING') else 1,
                                    m['id']))
        return members[0]

    mask_rows = []
    for gid, meta in sorted(group_meta.items()):
        keep = meta['keep']
        versions = {v: version_rep(meta, v) for v in ('ISIC2016', 'ISIC2017', 'ISIC2018', 'PH2')}
        retained = [m for m in meta['members'] if m['final_status'] == 'included']
        supp = [m for m in meta['supplementary']
                if m['official_split'] == 'test' and m['hash_state'] == 'CACHED'
                and m['mask_status'] in ('VALID', 'WARNING')]
        if not keep and not supp:
            continue

        def apply_selection(m, allow_fallback):
            """Give this record its own validated mask (never a fallback for val/test)."""
            if allow_fallback:
                if m['mask_status'] in ('VALID', 'WARNING'):
                    sel, reason, fb = m, f'train_native_{m["dataset"]}_mask', None
                else:
                    order = [v for v in ('ISIC2018', 'ISIC2017')
                             if versions.get(v) and versions[v]['mask_status'] in ('VALID', 'WARNING')]
                    if order:
                        sel = versions[order[0]]
                        reason = 'train_latest_year_valid_fallback'
                        fb = f"native_mask_{m['mask_status']}_fallback_to_{sel['dataset']}"
                    else:
                        sel, reason, fb = None, 'no_valid_training_mask_in_any_version', None
            else:
                if m['mask_status'] in ('VALID', 'WARNING'):
                    sel, reason, fb = m, f'{m["official_split"]}_official_split_mask_only', None
                else:
                    sel, reason, fb = None, 'invalid_official_mask', None

            if sel is None:
                m['final_mask_status'] = m['mask_status']
                m['mask_selection_reason'] = reason
                if m['final_status'] == 'included':
                    m['final_status'] = 'excluded'
                    m['exclusion_stage'] = 'mask'
                    m['exclusion_reason'] = reason
                return
            if sel is not m:
                for f in ('mask_exists', 'mask_decodable', 'mask_width', 'mask_height',
                          'foreground_pixel_count', 'background_pixel_count', 'foreground_ratio',
                          'unique_pixel_values', 'size_match', 'pixel_value_valid',
                          'foreground_valid', 'mask_status', 'mask_sha256'):
                    m[f] = sel[f]
                m['mask'] = sel['mask']
            m['selected_mask_path'] = sel['mask']
            m['selected_mask_dataset'] = sel['dataset']
            m['selected_mask_sha256'] = sel['mask_sha256']
            m['mask_selection_reason'] = reason
            m['fallback_reason'] = fb
            m['final_mask_status'] = sel['mask_status']

        for m in retained:
            apply_selection(m, allow_fallback=(m['official_split'] == 'train'))
        for m in supp:
            apply_selection(m, allow_fallback=False)

        retained = [m for m in meta['members'] if m['final_status'] == 'included']
        if retained:
            rep = retained[0]
        elif supp:
            rep = supp[0]
        else:
            rep = meta['members'][0]
        reason = (rep.get('mask_selection_reason') or 'no_retained_record_for_identity')

        cmps = {}
        for a, b in (('ISIC2016', 'ISIC2017'), ('ISIC2017', 'ISIC2018'), ('ISIC2016', 'ISIC2018')):
            va, vb = versions.get(a), versions.get(b)
            key = f'{a.lower()}_vs_{b.lower()}_consistent'
            if va and vb and va['mask_exists'] and vb['mask_exists']:
                if va['mask_sha256'] and va['mask_sha256'] == vb['mask_sha256']:
                    # Identical file bytes can never disagree at the pixel level.
                    cmps[key] = 'True'
                    cmps[key + '_status'] = 'CONSISTENT:identical_file_sha256'
                else:
                    st, note = masks_consistent(Path(va['mask']), Path(vb['mask']))
                    cmps[key] = '' if st == 'NOT_COMPARABLE' else str(st == 'CONSISTENT')
                    cmps[key + '_status'] = f'{st}:{note}'
            else:
                cmps[key] = ''
                cmps[key + '_status'] = 'NOT_AVAILABLE'

        comp_status = [v for k, v in cmps.items() if k.endswith('_status')]
        real = [s for s in comp_status if s.startswith(('CONSISTENT', 'INCONSISTENT'))]
        if not real:
            consistency = 'SINGLE_VERSION_OR_NOT_COMPARABLE'
        elif any(s.startswith('INCONSISTENT') for s in real):
            consistency = 'INCONSISTENT'
        else:
            consistency = 'CONSISTENT'

        row = {
            'image_identity': gid,
            'canonical_image_id': rep['id'] if rep else meta['members'][0]['id'],
            'canonical_image_path': rep['image'] if rep else meta['members'][0]['image'],
            'all_original_image_sources': ';'.join(
                f"{m['dataset']}/{m['official_split']}:{m['id']}" for m in meta['members']),
            'isic2016_mask_path': versions['ISIC2016']['mask'] if versions['ISIC2016'] else '',
            'isic2017_mask_path': versions['ISIC2017']['mask'] if versions['ISIC2017'] else '',
            'isic2018_mask_path': versions['ISIC2018']['mask'] if versions['ISIC2018'] else '',
            'ph2_mask_path': versions['PH2']['mask'] if versions['PH2'] else '',
            'selected_mask_path': (rep or {}).get('selected_mask_path') or '',
            'selected_mask_dataset': (rep or {}).get('selected_mask_dataset') or '',
            'selected_mask_sha256': (rep or {}).get('selected_mask_sha256') or '',
            'selection_reason': (rep or {}).get('mask_selection_reason') or reason,
            'fallback_reason': (rep or {}).get('fallback_reason') or '',
            'final_mask_status': (rep or {}).get('final_mask_status') or 'EXCLUDED',
            'mask_consistency_status': consistency,
            'final_status': (rep or {}).get('final_status', 'excluded'),
        }
        row.update(cmps)
        for v in ('ISIC2016', 'ISIC2017', 'ISIC2018', 'PH2'):
            m = versions.get(v)
            p = v.lower() + '_'
            if m:
                vals = {
                    'mask_sha256': m['mask_sha256'] or '',
                    'mask_width': m['mask_width'], 'mask_height': m['mask_height'],
                    'image_width': m['image_width'], 'image_height': m['image_height'],
                    'foreground_pixel_count': m['foreground_pixel_count'],
                    'background_pixel_count': m['background_pixel_count'],
                    'foreground_ratio': m['foreground_ratio'],
                    'unique_pixel_values': m['unique_pixel_values'],
                    'mask_exists': int(bool(m['mask_exists'])),
                    'size_match': '' if m['size_match'] is None else int(m['size_match']),
                    'pixel_value_valid': '' if m['pixel_value_valid'] is None else int(m['pixel_value_valid']),
                    'foreground_valid': '' if m['foreground_valid'] is None else int(m['foreground_valid']),
                    'mask_sha256_valid': int(bool(m['mask_sha256'])),
                    'mask_status': m['mask_status'],
                }
            else:
                vals = {f: '' for f in ('mask_sha256', 'mask_width', 'mask_height', 'image_width',
                                        'image_height', 'foreground_pixel_count', 'background_pixel_count',
                                        'foreground_ratio', 'unique_pixel_values', 'mask_exists',
                                        'size_match', 'pixel_value_valid', 'foreground_valid',
                                        'mask_sha256_valid', 'mask_status')}
            for f, val in vals.items():
                row[p + f] = val
        mask_rows.append(row)

    # ------------------------------------------------------------------
    # 8. final manifests
    # ------------------------------------------------------------------
    log('Stage 8: building final manifests')
    included = [r for r in recs if r['final_status'] == 'included']

    def row_out(r):
        return {
            'id': r['id'], 'image': r['image'], 'mask': r['selected_mask_path'] or r['mask'],
            'dataset': r['dataset'], 'domain': r['domain'], 'split': r['split'],
            'official_split': r['official_split'], 'patient_id': None, 'lesion_id': None,
            'sha256': r['sha256'], 'pixel_sha256': r['pixel_sha256'],
            'mask_sha256': r['selected_mask_sha256'] or r['mask_sha256'],
            'mask_status': r['final_mask_status'],
            'image_width': r['image_width'], 'image_height': r['image_height'],
            'mask_width': r['mask_width'], 'mask_height': r['mask_height'],
            'foreground_ratio': r['foreground_ratio'],
            'source_dataset': r['source_dataset'], 'original_split': r['original_split'],
            'group_id': r['group_id'], 'final_status': 'included',
            'mask_selection_reason': r['mask_selection_reason'],
        }

    split_rows = defaultdict(list)
    for r in included:
        split_rows[r['split']].append(r)

    supp_isic2016 = [r for r in recs
                     if r['dataset'] == 'ISIC2016' and r['official_split'] == 'test'
                     and r['hash_state'] == 'CACHED' and r['mask_status'] in ('VALID', 'WARNING')]

    # ------------------------------------------------------------------
    # 9. audit
    # ------------------------------------------------------------------
    log('Stage 9: final audit')

    # conflict report
    conflict_rows = []
    for gid, meta in group_meta.items():
        for m in meta['members']:
            if m['final_status'] == 'included' or m['exclusion_stage'] not in ('exact_duplicate', 'protocol'):
                continue
            if m['exclusion_stage'] == 'protocol' and not (
                    m['official_split'] == 'test' and meta['keep']):
                continue
            winners = meta['keep'] or [meta['members'][0]]
            for w in winners:
                if w is m:
                    continue
                if m['exclusion_stage'] == 'protocol':
                    ctype = 'supplementary_isic2016_test_overlap'
                elif m['official_split'] == 'train' and w['official_split'] == 'test':
                    ctype = 'train_vs_test_exact'
                elif m['official_split'] == 'val' and w['official_split'] == 'test':
                    ctype = 'val_vs_test_exact'
                elif m['official_split'] == 'train' and w['official_split'] == 'val':
                    ctype = 'train_vs_val_exact'
                elif m['official_split'] == 'test' and w['official_split'] == 'test':
                    ctype = 'cross_test_exact'
                else:
                    ctype = 'cross_dataset_exact'
                conflict_rows.append({
                    'image_id': m['id'], 'image_path': m['image'],
                    'source_dataset': m['dataset'], 'original_split': m['official_split'],
                    'conflicting_image_id': w['id'], 'conflicting_dataset': w['dataset'],
                    'conflicting_split': w['official_split'], 'conflict_type': ctype,
                    'sha256': m['sha256'] or '', 'pixel_sha256': m['pixel_sha256'] or '',
                    'patient_id': '', 'lesion_id': '',
                    'resolution': 'excluded' if m['exclusion_stage'] == 'exact_duplicate' else 'supplementary_only',
                    'exclusion_reason': m['exclusion_reason'],
                    'dataset_pair': f"{m['dataset']}-{w['dataset']}",
                })

    exact_excluded = [r for r in recs if r['exclusion_stage'] == 'exact_duplicate']
    near_excluded = [r for r in recs if r['exclusion_stage'] == 'near_duplicate']

    train_all = split_rows.get('train', [])
    val_all = split_rows.get('val', [])
    test_all = (split_rows.get('isic2017_test', []) + split_rows.get('isic2018_test', []) +
                split_rows.get('ph2_test', []))

    # quality checks
    path_ok = mask_ok = size_ok = pixel_ok = 0
    bad_paths = []
    for r in included:
        ok_i = Path(r['image']).is_file()
        ok_m = bool(r['selected_mask_path']) and Path(r['selected_mask_path']).is_file()
        path_ok += ok_i
        mask_ok += ok_m
        if not (ok_i and ok_m):
            bad_paths.append((r['id'], r['image'], r['selected_mask_path']))
        size_ok += bool(r['size_match'])
        pixel_ok += bool(r['pixel_value_valid'])
    invalid_final_masks = [r for r in included if r['final_mask_status'] not in ('VALID', 'WARNING')]

    included_images = {r['image'] for r in included}
    unresolved_all = [r for r in near_rows
                      if r['cross_split_conflict'] == 'True' and r['review_status'] == 'needs_human_review']
    # Only pairs whose two images both survive into the final dataset can leak.
    unresolved_cross = [r for r in unresolved_all
                        if r['image_a'] in included_images and r['image_b'] in included_images]

    def check(name, ok, detail, warn=False):
        return {'item': name, 'status': 'PASS' if ok else ('WARNING' if warn else 'FAIL'), 'detail': detail}

    sets_ph2 = {r['group_id'] for r in split_rows.get('ph2_test', [])}
    train_gids = {r['group_id'] for r in train_all}
    val_gids = {r['group_id'] for r in val_all}
    test_gids = {r['group_id'] for r in test_all}
    dup_in_train = [g for g, c in Counter(r['group_id'] for r in train_all).items() if c > 1]
    n_isic2018_test_gt = len(list((root / 'ISIC2018' / 'test_labels').glob('*_segmentation.png')))

    protocol = [
        check('train_contains_no_ph2', all(r['dataset'] != 'PH2' for r in train_all),
              f"{sum(1 for r in train_all if r['dataset'] == 'PH2')} PH2 rows in train"),
        check('val_contains_no_ph2', all(r['dataset'] != 'PH2' for r in val_all),
              f"{sum(1 for r in val_all if r['dataset'] == 'PH2')} PH2 rows in val"),
        check('train_contains_no_isic2016', all(r['dataset'] != 'ISIC2016' for r in train_all),
              f"{sum(1 for r in train_all if r['dataset'] == 'ISIC2016')} ISIC2016 rows in train"),
        check('val_does_not_contain_test_rows',
              all(r['official_split'] == 'val' for r in val_all),
              'val manifest built only from official val splits'),
        check('test_disjoint_from_train_and_val',
              not (test_gids & train_gids) and not (test_gids & val_gids),
              f'overlap train={len(test_gids & train_gids)} val={len(test_gids & val_gids)}'),
        check('ph2_only_in_ph2_manifest',
              all(r['dataset'] != 'PH2' for r in train_all + val_all),
              'PH2 rows appear only in final_test_ph2.json'),
        check('ph2_identity_disjoint_from_train_val',
              not (sets_ph2 & (train_gids | val_gids)),
              f'PH2 identities shared with train/val: {len(sets_ph2 & (train_gids | val_gids))}'),
        check('no_duplicate_identity_in_train', not dup_in_train,
              f'{len(dup_in_train)} duplicated identity groups in train'),
        check('patient_level_disjoint', False,
              'NOT VERIFIABLE: no patient_id metadata in local ISIC folders '
              '(ISIC2017 metadata contains only image_id, age, sex)', warn=True),
        check('lesion_level_disjoint', False,
              'NOT VERIFIABLE: no lesion_id metadata locally; exact-image identity is enforced but '
              'distinct photographs of one lesion cannot be linked', warn=True),
        check('all_final_paths_exist', path_ok == len(included) and mask_ok == len(included),
              f'image_ok={path_ok}/{len(included)} mask_ok={mask_ok}/{len(included)}'),
        check('all_final_masks_validated', len(invalid_final_masks) == 0,
              f'{len(invalid_final_masks)} final rows with non VALID/WARNING mask'),
        check('hash_cache_complete', not missing_hash and not stale_hash,
              f'missing={len(missing_hash)} stale={len(stale_hash)}'),
        check('isic2018_official_gt_present', n_isic2018_test_gt == 1000,
              f'ISIC2018 test GT masks={n_isic2018_test_gt} (expected 1000); '
              'ATTRIBUTION says "ISIC-2018 Challenge: Task 1: Test Ground Truth"'),
        check('official_test_masks_foreground_sane',
              not any(r['official_split'] == 'test' and r['final_status'] == 'included'
                      and r['foreground_ratio'] is not None and r['foreground_ratio'] >= 0.9999
                      for r in recs),
              'official test masks with foreground ratio >= 0.9999 are reported in '
              'mask_quality.final_test_degenerate_mask_rows; review before reporting metrics', warn=True),
        check('near_duplicate_review_complete', len(unresolved_cross) == 0,
              f'{len(unresolved_cross)} unresolved cross-split near-duplicate pairs still present in the '
              f'final dataset ({len(unresolved_all)} total unresolved, of {len(near_rows)} legacy candidates); '
              'requires human adjudication'),
    ]
    fail = [p for p in protocol if p['status'] == 'FAIL']
    warn = [p for p in protocol if p['status'] == 'WARNING']
    status = 'AUDITED' if not fail else 'BLOCKED'

    # ------------------------------------------------------------------
    # 10. write artefacts
    # ------------------------------------------------------------------
    outputs = {}
    for name, fname in SPLIT_FILES.items():
        rows = supp_isic2016 if name == 'isic2016_test' else split_rows.get(name, [])
        outputs[fname] = {
            'manifest_version': 3,
            'split': name,
            'status': 'SUPPLEMENTARY_NOT_PRIMARY' if name == 'isic2016_test' else status,
            'supplementary': name == 'isic2016_test',
            'generated_at': now_iso(),
            'n': len(rows),
            'dataset_counts': dict(Counter(r['dataset'] for r in rows)),
            'rows': [row_out(r) for r in rows],
        }

    audit = {
        'generated_at': now_iso(),
        'protocol_version': ('SUSD-BNet dataset protocol v3: ISIC2017+ISIC2018 primary, '
                             'ISIC2016 supplementary only, PH2 zero-shot external'),
        'status': status,
        'blocking_issues': [{'item': p['item'], 'detail': p['detail']} for p in fail],
        'warnings': [{'item': p['item'], 'detail': p['detail']} for p in warn],
        'raw_data': {
            'images_total': len(recs),
            'masks_total': sum(1 for r in recs if r['mask_exists']),
            'per_dataset': dict(Counter(r['dataset'] for r in recs)),
            'per_dataset_split': {f'{d}/{s}': c for (d, s), c in sorted(counts_raw.items())},
            'uniqueness': {
                'distinct_identities': len(groups),
                'identity_groups_with_multiple_members': len(multi),
                'distinct_sha256': len({r['sha256'] for r in recs if r['sha256']}),
                'distinct_pixel_sha256': len({r['pixel_sha256'] for r in recs if r['pixel_sha256']}),
            },
        },
        'hash_cache': {
            'path': str(Path(args.cache).resolve()),
            'rows': len(cache),
            'missing_hash_images': len(missing_hash),
            'stale_signature_images': len(stale_hash),
            'recomputed_hashes': 0,
            'access_mode': 'read-only (sqlite mode=ro)',
            'missing_examples': missing_hash[:20],
            'stale_examples': stale_hash[:20],
        },
        'duplicates': {
            'exact_identity_groups_multimember': len(multi),
            'exact_duplicate_images_excluded': len(exact_excluded),
            'near_duplicate_candidates_total': len(near_rows),
            'near_duplicate_reviewed_auto': sum(1 for r in near_rows if r['review_status'] != 'needs_human_review'),
            'near_duplicate_pending_human': sum(1 for r in near_rows if r['review_status'] == 'needs_human_review'),
            'near_duplicate_unresolved_total': len(unresolved_all),
            'near_duplicate_unresolved_active': len(unresolved_cross),
            'near_duplicate_images_excluded': len(near_excluded),
            'near_duplicate_adjudicated': sum(
                1 for r in near_rows if str(r['review_status']).startswith('adjudicated')),
            'near_decision_counts': dict(near_counts),
        },
        'split_conflicts': {
            'report_rows': len(conflict_rows),
            'train_vs_test_exact_rows': sum(1 for r in conflict_rows if r['conflict_type'] == 'train_vs_test_exact'),
            'train_vs_val_exact_rows': sum(1 for r in conflict_rows if r['conflict_type'] == 'train_vs_val_exact'),
            'val_vs_test_exact_rows': sum(1 for r in conflict_rows if r['conflict_type'] == 'val_vs_test_exact'),
            'cross_dataset_identity_groups': len({
                gid for gid, meta in group_meta.items()
                if len({m['dataset'] for m in meta['members'] if is_primary(m['dataset'])}) > 1}),
            'cross_test_identity_groups': len({gid for gid, meta in group_meta.items() if len(meta['tests']) > 1}),
            'patient_level_conflicts': None,
            'lesion_level_conflicts': None,
            'patient_level_note': 'not computable: no patient_id metadata',
            'lesion_level_note': 'not computable: no lesion_id metadata',
        },
        'mask_quality': {
            'checked': len(recs),
            'status_counts': dict(mask_status_all),
            'invalid': sum(1 for r in recs if r['mask_status'] == 'INVALID'),
            'missing': sum(1 for r in recs if r['mask_status'] == 'MISSING'),
            'warning': sum(1 for r in recs if r['mask_status'] == 'WARNING'),
            'size_mismatch': sum(1 for r in recs if r['size_match'] is False),
            'non_binary': sum(1 for r in recs if r['pixel_value_valid'] is False),
            'foreground_ratio_anomalies': sum(1 for r in recs if r['mask_status'] == 'WARNING'),
            'cross_version_inconsistent_identities': sum(
                1 for r in mask_rows if r['mask_consistency_status'] == 'INCONSISTENT'),
            'invalid_rows_in_final': len(invalid_final_masks),
            'rows_excluded_invalid_mask': sum(1 for r in recs if r['exclusion_stage'] == 'mask'),
            'test_rows_excluded_invalid_mask': sum(
                1 for r in recs if r['exclusion_stage'] == 'mask' and r['official_split'] == 'test'),
            'final_rows_foreground_warning_detail': [
                {'id': r['id'], 'dataset': r['dataset'], 'split': r['split'],
                 'foreground_ratio': r['foreground_ratio'], 'mask': r['selected_mask_path'],
                 'notes': r['mask_notes']}
                for r in recs
                if r['official_split'] in ('val', 'test')
                and r['mask_status'] == 'WARNING'
                and (r['final_status'] == 'included' or r['supplementary_included'])],
            'final_test_degenerate_mask_rows': [
                {'id': r['id'], 'dataset': r['dataset'], 'split': r['split'],
                 'foreground_ratio': r['foreground_ratio'], 'mask_status': r['mask_status'],
                 'mask': r['selected_mask_path']}
                for r in recs
                if r['official_split'] == 'test' and r['final_status'] == 'included'
                and r['foreground_ratio'] is not None and r['foreground_ratio'] >= 0.995],
            'invalid_detail': [{'id': r['id'], 'dataset': r['dataset'], 'split': r['official_split'],
                                'mask': r['mask'], 'status': r['mask_status'], 'notes': r['mask_notes']}
                               for r in recs if r['mask_status'] == 'INVALID'],
        },
        'final_dataset': {
            'final_train': len(train_all),
            'final_val': len(val_all),
            'final_test_isic2017': len(split_rows.get('isic2017_test', [])),
            'final_test_isic2018': len(split_rows.get('isic2018_test', [])),
            'final_test_ph2': len(split_rows.get('ph2_test', [])),
            'final_test_isic2016_supplementary': len(supp_isic2016),
            'train_dataset_counts': dict(Counter(r['dataset'] for r in train_all)),
            'val_dataset_counts': dict(Counter(r['dataset'] for r in val_all)),
        },
        'quality': {
            'image_path_verified': path_ok, 'mask_path_verified': mask_ok,
            'size_match_verified': size_ok, 'pixel_value_verified': pixel_ok,
            'missing_sha256': sum(1 for r in included if not r['sha256']),
            'missing_pixel_sha256': sum(1 for r in included if not r['pixel_sha256']),
            'mask_foreground_anomalies': sum(1 for r in included if r['final_mask_status'] == 'WARNING'),
            'bad_paths': bad_paths[:20],
        },
        'protocol_audit': protocol,
        'exclusions': dict(Counter(r['exclusion_stage'] for r in recs if r['final_status'] == 'excluded')),
        'notes': [
            'ISIC2016 excluded from train/val/primary test; final_test_isic2016.json is supplementary only.',
            'ISIC2018 official validation/test ground truth is present (100/1000 masks) and integrity-checked.',
            'PH2 is zero-shot external test only; never used for training or normalization statistics.',
            'Exact duplicates resolved with Test > Validation > Train; cross-test duplicates retained with ownership.',
            'Near-duplicates never merged transitively; only decisive same-photograph evidence triggers exclusion '
            f'(SHA256/Pixel SHA256, or SSIM >= {NEAR_DECISIVE_SSIM} with matching aspect ratio).',
            'No patient/lesion metadata exists locally: patient- and lesion-level independence cannot be verified.',
        ],
    }

    if args.no_write:
        print(json.dumps({'status': status, 'final_dataset': audit['final_dataset'],
                          'blocking': audit['blocking_issues']}, indent=2))
        return

    log('Stage 10: writing artefacts')

    # exact_duplicate_decisions.csv
    ed_rows = []
    for g in groups:
        if len(g) < 2:
            continue
        members = [recs[i] for i in g]
        gid = members[0]['group_id']
        canon = next((m for m in members if m['final_status'] == 'included'), members[0])
        shas = {m['sha256'] for m in members if m['sha256']}
        pixs = {m['pixel_sha256'] for m in members if m['pixel_sha256']}
        mt = 'sha256+pixel_sha256' if (len(shas) == 1 and len(pixs) == 1) else ('sha256' if len(shas) == 1 else 'pixel_sha256')
        for m in members:
            action = 'keep' if m['final_status'] == 'included' else 'exclude'
            ed_rows.append({
                'group_id': gid, 'image_id': m['id'], 'image_path': m['image'],
                'source_dataset': m['dataset'], 'original_split': m['official_split'],
                'sha256': m['sha256'] or '', 'pixel_sha256': m['pixel_sha256'] or '',
                'exact_match_type': mt, 'canonical_image': canon['id'],
                'final_action': action,
                'excluded_reason': '' if action == 'keep' else (m['exclusion_reason'] or 'duplicate'),
                'group_size': len(members),
            })
    write_csv(man / 'exact_duplicate_decisions.csv', ed_rows,
              ['group_id', 'image_id', 'image_path', 'source_dataset', 'original_split', 'sha256',
               'pixel_sha256', 'exact_match_type', 'canonical_image', 'final_action',
               'excluded_reason', 'group_size'])

    write_csv(man / 'split_conflict_report.csv', conflict_rows,
              ['image_id', 'image_path', 'source_dataset', 'original_split', 'conflicting_image_id',
               'conflicting_dataset', 'conflicting_split', 'conflict_type', 'sha256', 'pixel_sha256',
               'patient_id', 'lesion_id', 'resolution', 'exclusion_reason', 'dataset_pair'])

    mask_fields = ['image_identity', 'canonical_image_id', 'canonical_image_path',
                   'all_original_image_sources', 'isic2016_mask_path', 'isic2017_mask_path',
                   'isic2018_mask_path', 'ph2_mask_path',
                   'isic2016_vs_isic2017_consistent', 'isic2017_vs_isic2018_consistent',
                   'isic2016_vs_isic2018_consistent',
                   'isic2016_vs_isic2017_consistent_status', 'isic2017_vs_isic2018_consistent_status',
                   'isic2016_vs_isic2018_consistent_status', 'mask_consistency_status',
                   'selected_mask_path', 'selected_mask_dataset', 'selected_mask_sha256',
                   'selection_reason', 'fallback_reason', 'final_mask_status', 'final_status']
    for v in ('isic2016', 'isic2017', 'isic2018', 'ph2'):
        for f in ('mask_sha256', 'mask_width', 'mask_height', 'image_width', 'image_height',
                  'foreground_pixel_count', 'background_pixel_count', 'foreground_ratio',
                  'unique_pixel_values', 'mask_exists', 'size_match', 'pixel_value_valid',
                  'foreground_valid', 'mask_sha256_valid', 'mask_status'):
            mask_fields.append(f'{v}_{f}')
    write_csv(man / 'mask_selection_report.csv', mask_rows, mask_fields)

    near_fields = ['pair_id', 'image_a', 'image_b', 'dataset_a', 'dataset_b', 'split_a', 'split_b',
                   'original_hamming_distance', 'legacy_decision', 'final_decision', 'review_status',
                   'review_evidence', 'cross_split_conflict', 'resolution', 'exclusion_reason',
                   'ssim', 'ncc', 'aspect_ratio_ratio', 'image_a_size', 'image_b_size',
                   'group_a', 'group_b', 'priority_a', 'priority_b']
    write_csv(man / 'near_review_final.csv', near_rows, near_fields)

    for fname, obj in outputs.items():
        atomic_json(man / fname, obj)

    unified_rows = [row_out(r) for r in included]
    for r in supp_isic2016:
        d = row_out(r)
        d['split'] = 'isic2016_test'
        d['final_status'] = 'supplementary'
        unified_rows.append(d)
    atomic_json(man / 'final_manifest.json', {
        'manifest_version': 3,
        'status': status,
        'source': 'raw ISIC2017/ISIC2018 official folders + PH2; ISIC2016 supplementary only',
        'generated_at': now_iso(),
        'rows': unified_rows,
        'audit': audit,
    })
    atomic_json(man / 'final_audit.json', audit)

    safe = f"""# SAFE TO DELETE — SUSD-BNet dataset workspace

Generated: {now_iso()}
Audit status: **{status}**

Nothing listed here has been deleted automatically.

## 1. Temporary files that can be deleted

- `SUSD_BNet_3090_Research/audit_work/` — scratch analysis logs and intermediate CSVs.
- `manifests/*.tmp` — atomic-write scratch files.
- `scripts/__pycache__/`, `susd/__pycache__/` — Python bytecode caches.

## 2. Old manifests that can be archived (not deleted)

Move to `manifests/archive/` only after the final manifests are accepted:

- `merged_audited.json` (+ `.bak`) — legacy v2 manifest built with transitive near-duplicate union-find (superseded, kept as historical evidence).
- `merged_audited.near_candidates.csv` (+ `.bak`) — the original 2874-pair table; input of `near_review_final.csv`.
- `near_candidates_v2_backup.csv`
- `audit.json`, `audit.json.bak`, `audit_v2_backup.json`
- `exact_file_groups.csv`, `exact_pixels_groups.csv`, `exact_duplicate_split_report.csv`
- `manifest_v2_backup.json`
- `backup_before_final_20261030_125725/`

## 3. Files that must be kept permanently

- Every raw image and mask under `../data/ISIC2016`, `../data/ISIC2017`, `../data/ISIC2018`, `../data/PH2`.
- `manifests/image_hash_cache.sqlite3` — the only hash provenance; never delete.
- `manifests/merged_audited.near_candidates.csv` — original 2874 pairs (historical evidence).
- All `final_*.json`, `final_audit.json`, `exact_duplicate_decisions.csv`,
  `split_conflict_report.csv`, `mask_selection_report.csv`, `near_review_final.csv`, `train_stats.json`.
- `protocol_amendment.tex`, `README_CN.md`.

## 4. Conditions before deleting anything

1. `python scripts/validate_final_dataset.py` exits 0.
2. The smoke test in section F of the report completes.
3. `train_stats.json` SHA256 matches `final_train.json`.
4. Audit status is `AUDITED`, or remaining blockers are explicitly accepted in writing.
5. `manifests/` is archived outside the server.

## 5. Files still referenced by training / evaluation code

- `scripts/train.py` → `manifests/final_train.json`, `final_val.json`, `final_audit.json`, `train_stats.json`
- `scripts/evaluate.py` → `final_test_isic2017.json`, `final_test_isic2018.json`, `final_test_ph2.json`, `final_test_isic2016.json` (optional)
- `scripts/compute_stats.py` → `manifests/final_train.json`

Do **not** delete any file in section 5 while a job is running.
"""
    (Path(__file__).resolve().parents[1] / 'SAFE_TO_DELETE.md').write_text(safe, encoding='utf8')

    log(f'DONE in {time.time() - t0:.1f}s status={status}')
    print(json.dumps({
        'status': status,
        'final_dataset': audit['final_dataset'],
        'split_conflicts': audit['split_conflicts'],
        'duplicates': audit['duplicates'],
        'mask_quality': {k: v for k, v in audit['mask_quality'].items() if k != 'invalid_detail'},
        'blocking_issues': audit['blocking_issues'],
        'warnings': audit['warnings'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
