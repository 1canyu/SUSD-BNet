# SUSD-BNet

**Shared-Specific Sparse Unrolling and Optimization for Boundary-Aware Skin Lesion Segmentation**

This repository contains the PyTorch implementation of SUSD-BNet for skin-lesion segmentation. The implementation includes a shared-specific sparse reconstruction module, unrolled coefficient updates, boundary-guided feature fusion, training and evaluation scripts, and an internal ablation configuration.

> **Release scope.** This README describes only the files included in the accompanying source archive. Dataset manifests, raw datasets, pretrained checkpoints, the hash-cache construction utility, and several post-processing/analysis scripts are not included. The limitations and prerequisites below are therefore important for reproducing the complete experimental pipeline.

## 1. Method overview

SUSD-BNet follows an encoder-decoder segmentation architecture. The main implementation is in `susd/model.py`.

- **Shared-Specific Sparse Unrolling Module (SSUM).** Five encoder feature levels are aligned to a common channel dimension and processed by a shared/specific dictionary representation. The implementation uses two coefficient branches: a shared dictionary and a domain-conditioned specific dictionary.
- **Curvature-aware coefficient updates.** The SSUM implementation provides a damped joint update using matrix-free conjugate-gradient iterations (`use_lm`) and a spatially varying Jacobi-diagonal correction (`use_mnc`).
- **Learned proximal thresholding.** Input-dependent threshold maps are used to shrink the shared and specific coefficient maps. Setting `adaptive_threshold=false` switches to scalar thresholds for the corresponding ablation.
- **Boundary-guided fusion.** The `BCBGF` module combines region and edge features at four decoder skip connections. Its gate supports `bfgs`, `gd`, `feedforward`, and `none` variants. The default configuration uses an 8-dimensional gate representation and two BFGS update steps.
- **Training objective.** `susd/data.py` implements Dice and binary cross-entropy region losses, together with sparse, dictionary-orthogonality, and boundary-supervision terms.

The paper terminology LM-JP, SS-MNC, and LPTM describes the corresponding operations within SSUM. In the submitted code, these operations are implemented within the `SSUM` class in `susd/model.py`; they are not separate Python modules.

## 2. Repository structure

```text
SUSD-BNet/
├── configs/
│   └── ablations.json
├── scripts/
│   ├── compute_stats.py
│   ├── evaluate.py
│   ├── paired_bootstrap.py
│   ├── prepare_data.py
│   ├── run_experiments.sh
│   ├── summarize.py
│   └── train.py
├── susd/
│   ├── audit.py
│   ├── data.py
│   ├── metrics.py
│   └── model.py
├── README.md
├── README_CN.md
├── requirements.txt
└── .gitignore
```

### Main files

| File | Description |
|---|---|
| `susd/model.py` | SUSD-BNet architecture, SSUM, BCBGF, and model configuration |
| `susd/data.py` | Dataset loading, manifest validation, augmentation, normalization, boundary targets, and loss functions |
| `susd/audit.py` | Dataset identity, mask-integrity, split-conflict, and near-duplicate audit utilities |
| `susd/metrics.py` | Per-case segmentation and boundary metrics |
| `scripts/train.py` | Single-process or PyTorch Distributed Data Parallel (DDP) training |
| `scripts/evaluate.py` | Frozen-checkpoint evaluation on specified test splits |
| `scripts/prepare_data.py` | Dataset inventory, audit, and manifest generation |
| `scripts/compute_stats.py` | Computes train-split-only RGB normalization statistics and binds them to the exact training manifest |
| `scripts/summarize.py` | Aggregates per-seed test summaries using mean and sample standard deviation |
| `scripts/paired_bootstrap.py` | Paired seed-and-case bootstrap comparison between the full model and one ablation |
| `scripts/run_experiments.sh` | Shell orchestration for training, evaluation, ablations, summary, and paired-bootstrap workflows |
| `configs/ablations.json` | Model variants and ablation switches |

## 3. Environment

The code requires Python 3.10 or later and a PyTorch build compatible with the installed NVIDIA driver and CUDA runtime.

Install a CUDA-enabled PyTorch version appropriate for your system first. Then install the listed dependencies:

```bash
pip install -r requirements.txt
```

The dataset-audit near-duplicate stage imports `scikit-image` when it evaluates candidate pairs. It is not currently listed in `requirements.txt`; install it if you use that stage:

```bash
pip install scikit-image
```

Check the GPU environment:

```bash
nvidia-smi
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('available:', torch.cuda.is_available()); print('gpu_count:', torch.cuda.device_count())"
```

The included `requirements.txt` lists `torch>=2.3`, `numpy`, `Pillow`, `scipy`, and `pytest`. It does not pin exact versions. For a reproducible release, record the exact Python, PyTorch, CUDA, driver, and package versions used for the reported experiments.

## 4. Dataset organization

The data are not included in this repository. Download the datasets from their official sources and organize them locally.

The inventory code in `susd/audit.py` looks for the following layout:

```text
data/
├── ISIC2016/
│   ├── train_images/
│   ├── train_labels/
│   ├── val_images/
│   ├── val_labels/
│   ├── test_images/
│   └── test_labels/
├── ISIC2017/
│   ├── train_images/
│   ├── train_labels/
│   ├── val_images/
│   ├── val_labels/
│   ├── test_images/
│   └── test_labels/
├── ISIC2018/
│   ├── train_images/
│   ├── train_labels/
│   ├── val_images/
│   ├── val_labels/
│   ├── test_images/
│   └── test_labels/
└── PH2/
    └── PH2 Dataset images/
        └── IMDxxx/
            ├── IMDxxx_Dermoscopic_Image/
            │   └── IMDxxx.bmp
            └── IMDxxx_lesion/
                └── IMDxxx_lesion.bmp
```

For ISIC, image and mask names must follow the conventions implemented in `susd/audit.py`. The script expects `_Segmentation.png` for ISIC2016 masks and `_segmentation.png` for ISIC2017/2018 masks. PH2 masks are expected under the matching `IMDxxx_lesion` directory.

### Dataset protocol implemented by the audit code

- ISIC2017 and ISIC2018 are the primary source datasets for training and validation.
- ISIC2017 and ISIC2018 official test splits are evaluated as source-domain test sets.
- PH2 is represented as an external test split and is not accepted in the training or validation manifests.
- ISIC2016 is treated as supplementary data; it is not accepted in the primary training manifest.

The training script selects checkpoints using the equal-weight average of the ISIC2017 and ISIC2018 validation Dice scores. The evaluation script defaults to `isic2017_test`, `isic2018_test`, and `ph2_test`.

## 5. Data audit and manifests: important prerequisites

`prepare_data.py` does not create the image-hash cache. It expects a pre-existing SQLite database at:

```text
manifests/image_hash_cache.sqlite3
```

The database must contain the `hashes` table and the fields read by `susd/audit.py` (`path`, file signature fields, SHA-256, pixel SHA-256, dHash, and hash version). The cache is opened read-only. A cache-generation utility is not included in this source archive.

The preparation script can be invoked as follows **only after a compatible cache has been supplied**:

```bash
python scripts/prepare_data.py \
  --data-root ../data \
  --manifests manifests \
  --cache manifests/image_hash_cache.sqlite3
```

If a reviewed near-duplicate decision file is available, pass it explicitly:

```bash
python scripts/prepare_data.py \
  --data-root ../data \
  --manifests manifests \
  --cache manifests/image_hash_cache.sqlite3 \
  --near-review-final manifests/near_review_final.csv
```

The script writes per-split manifests and audit reports under `manifests/`, including `final_train.json`, `final_val.json`, `final_test_isic2017.json`, `final_test_isic2018.json`, `final_test_ph2.json`, and `final_audit.json`.

Training and evaluation require the audit status to be `AUDITED`. The `--smoke` and `--allow-unresolved-audit` options are for debugging only; results obtained with unresolved audit issues must not be reported as paper results.

> **Important reproducibility note:** The SQLite hash-cache builder and any original near-duplicate candidate-generation utility are not included in this archive. Consequently, `prepare_data.py` is not a fully standalone, from-scratch data-preparation pipeline in this release.

## 6. Training prerequisites

Before training, the `manifests/` directory must contain at least:

```text
manifests/
├── final_train.json
├── final_val.json
├── final_audit.json
└── train_stats.json
```

`train_stats.json` must contain:
- `mean`: three-channel training-set normalization mean;
- `std`: three-channel training-set normalization standard deviation;
- `manifest_sha256`: SHA-256 of the exact bytes of `final_train.json`;
- `n_train`: number of rows in `final_train.json`.

The training code verifies the hash binding and sample count. Statistics must be calculated from the training split only. The included `scripts/compute_stats.py` generates this file after the manifests and audit report are ready:

```bash
python scripts/compute_stats.py --manifests manifests
```

The script reads only `final_train.json`, resizes RGB images to 256 × 256 using bilinear interpolation, computes per-channel mean and standard deviation, and writes `manifests/train_stats.json`. It refuses to calculate publication statistics unless the audit status is `AUDITED`. The `--allow-unresolved-audit` option is only for provisional debugging/smoke runs; regenerate the statistics after the audit is resolved.

## 7. Training

### 7.1 Main model

The included shell script runs the main model with three visible GPUs (`CUDA_VISIBLE_DEVICES=0,1,2`) using PyTorch DDP:

```bash
SUSD_SEEDS="11 22 33 44 55" \
SUSD_EPOCHS=200 \
bash scripts/run_experiments.sh main
```

The shell script defaults to seeds `11 22` if `SUSD_SEEDS` is not set. The command above explicitly requests five seeds; it does not imply that five-seed results are already included in this repository.

Default settings in `run_experiments.sh`:
- 3 GPUs for DDP;
- 200 epochs;
- input resolution 256;
- per-GPU batch size 2 and gradient accumulation 2 for the main model;
- effective global batch size 12;
- default learning rate `3e-4`, unless `configs/selected_lrs.json` is present and provides a selected value;
- output directory `runs/`.

The main model checkpoints are written to:

```text
runs/full/seed_<SEED>/best.pt
runs/full/seed_<SEED>/last.pt
```

### 7.2 Ablation models

The default ablation list in `run_experiments.sh` is:

```text
A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate
```

Run the default ablations:

```bash
SUSD_SEEDS="11 22 33 44 55" \
SUSD_EPOCHS=200 \
bash scripts/run_experiments.sh ablate
```

To run a selected list of variants defined in `configs/ablations.json`, pass the names as the second argument. For example:

```bash
SUSD_SEEDS="11 22 33 44 55" \
bash scripts/run_experiments.sh ablate "A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate A7_bfgs"
```

The configuration file contains additional switches for shared/specific branches, domain conditioning, threshold type, unrolling stages, conjugate-gradient steps, and BFGS steps. A variant is only executed when it is included in the command.

### 7.3 Smoke test

A smoke run is intended only to check code execution on a small subset. It is not suitable for reporting performance:

```bash
SUSD_SMOKE=1 \
SUSD_SEEDS="11" \
SUSD_EPOCHS=1 \
SUSD_OUT=runs_smoke \
SUSD_RESOLUTION=64 \
SUSD_MAX_TRAIN_SAMPLES=60 \
SUSD_MAX_VAL_SAMPLES=24 \
SUSD_BATCH_MAIN=1 \
SUSD_ACCUM_MAIN=1 \
bash scripts/run_experiments.sh main
```

The smoke option requires positive train and validation sample limits. It can bypass an unresolved audit for debugging, but the resulting checkpoints and metrics must not be used as reported experimental results.

## 8. Evaluation

Evaluate a trained checkpoint on the default source test splits and the PH2 external test split:

```bash
python scripts/evaluate.py \
  --checkpoint runs/full/seed_11/best.pt \
  --manifests manifests \
  --splits isic2017_test isic2018_test ph2_test \
  --out runs/full/seed_11/test_metrics
```

The default PH2 conditioning option is `--ph2-token mean`, which uses the mean of the trained ISIC2017 and ISIC2018 source-domain embeddings. The alternative `--ph2-token domain` uses the domain index supplied by the dataset loader. In the current code, `PH2` is not an explicit entry in `DOMAINS` and therefore falls back to index 0; do not treat this option as a dedicated PH2 embedding without first revising and validating the domain mapping.

To save input images, ground-truth masks, predicted masks, and probability maps:

```bash
python scripts/evaluate.py \
  --checkpoint runs/full/seed_11/best.pt \
  --manifests manifests \
  --save-predictions
```

Evaluation uses a probability threshold of 0.5. `susd/metrics.py` reports Dice, IoU, HD95, ASD, boundary F1, sensitivity, specificity, accuracy, and thresholded IoU. HD95 and ASD are measured in pixels on the resized evaluation grid, not in millimetres. Boundary F1 uses a 2-pixel matching tolerance.

To evaluate all configured seeds for the full model and automatically generate the multi-seed summary:

```bash
SUSD_SEEDS="11 22 33 44 55" bash scripts/run_experiments.sh eval
```

To evaluate selected ablations and run the default PH2 paired-bootstrap comparison:

```bash
SUSD_SEEDS="11 22 33 44 55" \\
bash scripts/run_experiments.sh eval-ablate "A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate"
```

These commands assume the corresponding checkpoints already exist under `runs/`.

## 9. Multi-seed summaries and paired bootstrap analysis

After evaluating each seed, `scripts/evaluate.py` writes `summary.json` and per-case `cases.csv` under each seed's `test_metrics/` directory.

### 9.1 Mean and sample standard deviation across seeds

For the full model:

```bash
python scripts/summarize.py --run-root runs/full
```

For an ablation, pass its run directory, for example:

```bash
python scripts/summarize.py --run-root runs/A4_lm_mnc
```

The script reads `seed_*/test_metrics/summary.json` and writes `five_seed_summary.json` by default. The reported standard deviation is the **sample standard deviation across independent seeds**, not the standard deviation across individual test cases.

### 9.2 Paired seed-and-case bootstrap

Compare the full model with one ablation using identical held-out cases:

```bash
python scripts/paired_bootstrap.py \\
  --full-root runs/full \\
  --ablation-root runs/A4_lm_mnc \\
  --dataset ph2_test \\
  --metric dice \\
  --repeats 2000 \\
  --seed 2026
```

Supported datasets are `ph2_test`, `isic2017_test`, `isic2018_test`, and `source_macro`. Supported metrics are `dice`, `iou`, `hd95`, `asd`, and `boundary_f1`. At least two common completed seeds are required, and the script checks that the compared runs contain identical case IDs for each seed and split.

The reported difference is `full - ablation`. A positive difference favors the full model for Dice, IoU, and boundary F1; a negative difference favors the full model for HD95 and ASD, where lower values are better. The script resamples both seeds and test cases and reports a percentile 95% confidence interval. Its own output warns that inference is exploratory if variants or hypotheses were selected after inspecting test scores.

## 10. Ablation configuration

`configs/ablations.json` defines the available variants. Examples include:

| Variant | Configuration intent |
|---|---|
| `full` | Full SUSD-BNet |
| `A0_aligned` | Disable SSUM and boundary gate |
| `A1_ista` | First-order update without LM/MNC, with gate disabled |
| `A2_lm` | LM update without MNC, with gate disabled |
| `A3_mnc` | MNC update without LM, with gate disabled |
| `A4_lm_mnc` | LM and MNC together, with gate disabled |
| `A5_ff_gate` | Feed-forward boundary gate |
| `A6_gd_gate` | Gradient-descent boundary gate |
| `A7_bfgs` | BFGS boundary gate |
| `shared_only` / `specific_only` | Disable one dictionary branch |
| `no_domain_condition` | Disable domain conditioning |
| `scalar_threshold` | Replace adaptive thresholds with scalar thresholds |
| `T1` / `T3` | Change the number of unrolling stages |
| `q1` / `q4` | Change the number of conjugate-gradient steps |
| `J0` / `J1` / `J4` | Change the number of BFGS steps |

The shell script's default ablation list includes only `A0_aligned` through `A6_gd_gate`; other variants must be passed explicitly.

## 11. Current release limitations

The uploaded source archive contains the files listed in Section 2. It does **not** currently include:

- raw ISIC or PH2 images and masks;
- generated manifests or `train_stats.json`;
- the SQLite hash-cache generation utility;
- pretrained model checkpoints;
- `scripts/benchmark_inference.py`, `scripts/param_breakdown.py`, or `scripts/tune_lr.py`;
- a `tests/` directory.

As a result:
1. Training cannot start until valid manifests, an `AUDITED` audit record, and a matching `train_stats.json` have been supplied.
2. `prepare_data.py` requires a compatible prebuilt SQLite hash cache.
3. The shell modes `eval` and `eval-ablate` rely on the included `summarize.py` and `paired_bootstrap.py`; these scripts must remain in `scripts/` for those modes to work.
4. No pretrained weights or benchmark results are distributed with this source archive.

These omissions are stated explicitly to avoid implying that the current archive provides a complete one-command reproduction of all paper tables.

## 12. License and citation

No `LICENSE` file is included in the supplied archive. Before public release, add a license that you have the right to apply to this code. Until a license is added, users should not assume that the source is released under an open-source license.

When the associated paper is published, replace this section with its full citation and DOI.

## 13. Contact

For questions about the implementation or reproducibility, please open an issue in the project repository or contact the corresponding author after the public repository has been created.
