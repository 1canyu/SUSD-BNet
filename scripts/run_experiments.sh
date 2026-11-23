#!/usr/bin/env bash
# Run from the root of SUSD_BNet_3090_Research.
# Requires first: python scripts/prepare_data.py and python scripts/compute_stats.py
# (protocol v3: reads manifests/final_train.json + final_val.json, gated on final_audit.json).
set -euo pipefail
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
NPROC=3
SEED_LIST="${SUSD_SEEDS:-11 22}"
read -r -a SEEDS <<< "$SEED_LIST"
OUT_ROOT="${SUSD_OUT:-runs}"
EPOCHS="${SUSD_EPOCHS:-200}"
BATCH_MAIN="${SUSD_BATCH_MAIN:-2}"
ACCUM_MAIN="${SUSD_ACCUM_MAIN:-2}"
BATCH_ABLATE="${SUSD_BATCH_ABLATE:-2}"
ACCUM_ABLATE="${SUSD_ACCUM_ABLATE:-6}"
RESOLUTION="${SUSD_RESOLUTION:-256}"
MAX_TRAIN="${SUSD_MAX_TRAIN_SAMPLES:-0}"
MAX_VAL="${SUSD_MAX_VAL_SAMPLES:-0}"
MANIFESTS="${SUSD_MANIFESTS:-manifests}"
# SUSD_SMOKE=1 permits a non-AUDITED audit for a program-only smoke run with a data subset.
SMOKE_FLAG=""
if [[ "${SUSD_SMOKE:-0}" == "1" ]]; then SMOKE_FLAG="--smoke"; fi
EVAL_FLAGS=""
if [[ "${SUSD_ALLOW_BLOCKED:-0}" == "1" ]]; then EVAL_FLAGS="--allow-unresolved-audit"; fi
# Use the pilot LR for each explicit variant, or reuse the full-model LR for ablations.
get_lr() {
  python - "$1" <<'PYLR'
import json,sys
from pathlib import Path
p=Path('configs/selected_lrs.json')
if p.exists():
    meta=json.loads(p.read_text())
    key=sys.argv[1] if sys.argv[1] in meta else ('full' if 'full' in meta else None)
    if key is None:
        raise SystemExit(f'Missing LR for {sys.argv[1]} and no shared full-model LR in {p}')
    print(meta[key]['lr'])
else:
    print('0.0003')
PYLR
}

case "${1:-}" in
  main)
    # 3 RTX 3090 in DDP. Global batch = 2 x 3 x 2 = 12.
    lr="$(get_lr full)"
    for s in "${SEEDS[@]}"; do
      CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=$NPROC \
        scripts/train.py --variant full --seed "$s" --lr "$lr" --epochs "$EPOCHS" \
        --batch-per-gpu "$BATCH_MAIN" --accum "$ACCUM_MAIN" --resolution "$RESOLUTION" \
        --max-train-samples "$MAX_TRAIN" --max-val-samples "$MAX_VAL" --out "$OUT_ROOT" \
        --manifests "$MANIFESTS" $SMOKE_FLAG \
        2>&1 | tee "train_full_seed${s}.log"
    done
    ;;
  eval)
    for s in "${SEEDS[@]}"; do
      CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --checkpoint "$OUT_ROOT/full/seed_${s}/best.pt" \
        --manifests "$MANIFESTS" $EVAL_FLAGS \
        --out "$OUT_ROOT/full/seed_${s}/test_metrics"
    done
    python scripts/summarize.py --run-root "$OUT_ROOT/full"
    ;;
  eval-ablate)
    read -r -a variants <<< "${2:-A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate}"
    for variant in "${variants[@]}"; do
      for s in "${SEEDS[@]}"; do
        CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --checkpoint "$OUT_ROOT/${variant}/seed_${s}/best.pt" \
          --manifests "$MANIFESTS" $EVAL_FLAGS \
          --out "$OUT_ROOT/${variant}/seed_${s}/test_metrics"
      done
      python scripts/summarize.py --run-root "$OUT_ROOT/${variant}"
      if (( ${#SEEDS[@]} >= 2 )); then
          python scripts/paired_bootstrap.py \
            --full-root "$OUT_ROOT/full" \
            --ablation-root "$OUT_ROOT/${variant}" \
            --dataset ph2_test
      else
          echo "跳过 Paired Bootstrap：当前只有 ${#SEEDS[@]} 个随机种子，需要至少2个。"
      fi
    done
    ;;
  ablate)
    # 3 independent single-card trials at a time, effective batch 2 x 1 x 6 = 12.
    # SUSD_SEEDS="11 22 33" may be used for an exploratory 3-seed run;
    # the default remains five seeds for publication tables.
    # Pass a space-separated variant list as second argument.
    read -r -a variants <<< "${2:-A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate}"
    for s in "${SEEDS[@]}"; do
      for ((i=0;i<${#variants[@]};i+=3)); do
        jobs=()
        for gpu in 0 1 2; do
          idx=$((i+gpu))
          ((idx < ${#variants[@]})) || continue
          variant="${variants[$idx]}"
          lr="$(get_lr "$variant")"
          CUDA_VISIBLE_DEVICES="$gpu" python scripts/train.py --variant "$variant" --seed "$s" --lr "$lr" \
            --epochs "$EPOCHS" --batch-per-gpu "$BATCH_ABLATE" --accum "$ACCUM_ABLATE" \
            --resolution "$RESOLUTION" --max-train-samples "$MAX_TRAIN" --max-val-samples "$MAX_VAL" \
            --out "$OUT_ROOT" --manifests "$MANIFESTS" $SMOKE_FLAG \
            >"train_${variant}_${s}.log" 2>&1 &
          jobs+=("$!")
        done
        for job in "${jobs[@]}"; do wait "$job"; done
      done
    done
    ;;
  *)
    echo "Usage: bash scripts/run_experiments.sh main|eval|ablate|eval-ablate [\"variant1 variant2 ...\"]" >&2
    exit 1
    ;;
esac
