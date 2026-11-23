# SUSD-BNet

**面向边界感知皮肤病变分割的共享–特定稀疏展开与优化网络**

本仓库提供 SUSD-BNet 的 PyTorch 实现，包括共享–特定稀疏重构、展开式系数更新、边界引导特征融合，以及训练、测试和内部消融配置。

> **当前公开版本的范围说明：** 本 README 仅描述本次代码压缩包中实际包含的文件。当前版本不包含原始数据集、数据 manifests、预训练权重、哈希缓存生成工具，以及部分实验统计/后处理脚本。以下限制和前置条件需要在复现实验前确认。

## 1. 方法概述

SUSD-BNet 采用编码器–解码器分割架构，主要实现位于 `susd/model.py`。

- **Shared-Specific Sparse Unrolling Module（SSUM）：** 将五个编码器尺度的特征对齐到统一通道维度，并通过共享字典与域条件特定字典进行稀疏表示。
- **曲率感知系数更新：** SSUM 中通过 `use_lm` 实现阻尼联合更新和矩阵自由共轭梯度迭代，通过 `use_mnc` 实现空间变化 Jacobi 对角校正。
- **学习型近端阈值化：** 对共享和特定系数图使用输入相关阈值进行收缩；消融配置 `adaptive_threshold=false` 可切换为标量阈值。
- **边界引导融合：** `BCBGF` 在四个解码器跳跃连接处融合区域与边缘特征。门控支持 `bfgs`、`gd`、`feedforward` 和 `none`。默认使用 8 维门控表示和两步 BFGS 更新。
- **训练目标：** `susd/data.py` 实现 Dice 与二元交叉熵区域损失，以及稀疏、字典正交和边界监督项。

论文中的 LM-JP、SS-MNC 和 LPTM 对应 SSUM 内部的优化操作。在当前上传代码中，这些操作实现于 `susd/model.py` 的 `SSUM` 类中，并非三个独立 Python 文件。

## 2. 仓库结构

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

| 文件 | 功能 |
|---|---|
| `susd/model.py` | SUSD-BNet 主体、SSUM、BCBGF 和模型配置 |
| `susd/data.py` | 数据读取、manifest 校验、数据增强、归一化、边界目标和损失函数 |
| `susd/audit.py` | 数据身份、掩膜完整性、划分冲突和近重复审计工具 |
| `susd/metrics.py` | 逐例分割及边界指标 |
| `scripts/train.py` | 单进程或 PyTorch DDP 训练 |
| `scripts/evaluate.py` | 冻结 checkpoint 的测试集评估 |
| `scripts/prepare_data.py` | 数据清单、审计和 manifest 生成 |
| `scripts/compute_stats.py` | 仅使用训练集计算 RGB 归一化统计量，并绑定训练 manifest |
| `scripts/summarize.py` | 汇总多个随机种子的均值和样本标准差 |
| `scripts/paired_bootstrap.py` | 完整模型与单个消融模型之间的配对 seed-and-case Bootstrap 比较 |
| `scripts/run_experiments.sh` | 训练、测试、消融、结果汇总和 Bootstrap 分析的 Shell 调度 |
| `configs/ablations.json` | 模型变体及消融开关 |

## 3. 环境配置

代码使用 Python 3.10 或更高版本，并要求 PyTorch 与本机 NVIDIA 驱动及 CUDA 运行环境兼容。

请先根据本机驱动安装合适的 CUDA 版 PyTorch，再安装依赖：

```bash
pip install -r requirements.txt
```

数据审计中的近重复候选分析会在执行时导入 `scikit-image`。该依赖目前没有列入 `requirements.txt`；如果需要运行该步骤，请额外安装：

```bash
pip install scikit-image
```

检查 GPU 环境：

```bash
nvidia-smi
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('available:', torch.cuda.is_available()); print('gpu_count:', torch.cuda.device_count())"
```

当前 `requirements.txt` 包含 `torch>=2.3`、`numpy`、`Pillow`、`scipy` 和 `pytest`，没有锁定精确版本。正式公开前建议记录实际实验所用的 Python、PyTorch、CUDA、驱动及依赖版本。

## 4. 数据集目录

本仓库不分发原始数据。请从数据集官方渠道获取数据，并在本地按以下结构组织。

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

ISIC 图像与掩膜文件名必须符合 `susd/audit.py` 中的匹配规则：ISIC2016 掩膜使用 `_Segmentation.png` 后缀，ISIC2017/2018 使用 `_segmentation.png`。PH2 掩膜应位于对应病例的 `IMDxxx_lesion` 目录中。

### 代码实现的数据协议

- ISIC2017 和 ISIC2018 是主要源域训练与验证数据集。
- ISIC2017 和 ISIC2018 官方测试集用于源域测试。
- PH2 作为外部测试集，不允许进入训练或验证 manifest。
- ISIC2016 作为补充数据，不允许进入主要训练 manifest。

训练脚本依据 ISIC2017 和 ISIC2018 验证 Dice 的等权平均选择 checkpoint。测试脚本默认评估 `isic2017_test`、`isic2018_test` 和 `ph2_test`。

## 5. 数据审计与 manifests：重要前置条件

`prepare_data.py` **不会生成图像哈希缓存**。它要求预先提供：

```text
manifests/image_hash_cache.sqlite3
```

该 SQLite 数据库必须包含 `hashes` 表，以及 `susd/audit.py` 读取的字段，包括 `path`、文件属性签名、SHA-256、像素 SHA-256、dHash 和哈希版本。程序以只读方式打开该缓存。本次代码压缩包没有包含缓存生成工具。

在提供兼容缓存后，可以运行：

```bash
python scripts/prepare_data.py \
  --data-root ../data \
  --manifests manifests \
  --cache manifests/image_hash_cache.sqlite3
```

如果已有人工复核的近重复决策文件，可以显式传入：

```bash
python scripts/prepare_data.py \
  --data-root ../data \
  --manifests manifests \
  --cache manifests/image_hash_cache.sqlite3 \
  --near-review-final manifests/near_review_final.csv
```

脚本会在 `manifests/` 下生成分割清单和审计报告，包括 `final_train.json`、`final_val.json`、`final_test_isic2017.json`、`final_test_isic2018.json`、`final_test_ph2.json` 和 `final_audit.json`。

训练和正式测试要求审计状态为 `AUDITED`。`--smoke` 和 `--allow-unresolved-audit` 仅用于调试；审计未解决时得到的结果不能作为论文正式结果报告。

> **重要：** 当前压缩包不包含 SQLite 哈希缓存生成工具，也不包含原始近重复候选生成工具。因此，本版本的 `prepare_data.py` 不是一个从原始数据开始即可独立运行的完整数据准备流程。

## 6. 训练前置文件

开始训练前，`manifests/` 至少需要包含：

```text
manifests/
├── final_train.json
├── final_val.json
├── final_audit.json
└── train_stats.json
```

`train_stats.json` 必须包含以下字段：

- `mean`：仅由训练集计算的三通道归一化均值；
- `std`：仅由训练集计算的三通道归一化标准差；
- `manifest_sha256`：当前 `final_train.json` 文件内容的 SHA-256；
- `n_train`：`final_train.json` 中的样本数量。

训练代码会检查哈希绑定关系和样本数。归一化统计量必须仅使用训练集计算。当前仓库包含 `scripts/compute_stats.py`，在 manifests 和审计报告准备完成后运行：

```bash
python scripts/compute_stats.py --manifests manifests
```

该脚本只读取 `final_train.json`，将 RGB 图像使用双线性插值调整至 256 × 256，计算逐通道均值和标准差，并生成 `manifests/train_stats.json`。只有审计状态为 `AUDITED` 时才允许生成正式统计量。`--allow-unresolved-audit` 仅用于临时调试或 smoke test；审计解决后必须重新计算统计量。

## 7. 模型训练

### 7.1 完整模型

当前 `run_experiments.sh` 将三张可见 GPU（`CUDA_VISIBLE_DEVICES=0,1,2`）用于 PyTorch DDP：

```bash
SUSD_SEEDS="11 22 33 44 55" \
SUSD_EPOCHS=200 \
bash scripts/run_experiments.sh main
```

如果不设置 `SUSD_SEEDS`，脚本默认只运行种子 `11 22`。上面的命令显式指定五个种子，并不代表本仓库已经包含五种子训练结果。

`run_experiments.sh` 的默认设置：

- DDP 使用 3 张 GPU；
- 训练 200 epochs；
- 输入分辨率 256；
- 完整模型每卡 batch size 为 2，梯度累积为 2；
- 有效全局 batch size 为 12；
- 默认学习率为 `3e-4`；如果存在 `configs/selected_lrs.json` 且包含对应配置，则使用其中的学习率；
- 输出目录为 `runs/`。

模型权重输出位置：

```text
runs/full/seed_<SEED>/best.pt
runs/full/seed_<SEED>/last.pt
```

### 7.2 消融实验

`run_experiments.sh` 默认执行以下消融变体：

```text
A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate
```

运行默认消融：

```bash
SUSD_SEEDS="11 22 33 44 55" \
SUSD_EPOCHS=200 \
bash scripts/run_experiments.sh ablate
```

也可以通过第二个参数指定 `configs/ablations.json` 中定义的变体：

```bash
SUSD_SEEDS="11 22 33 44 55" \
bash scripts/run_experiments.sh ablate "A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate A7_bfgs"
```

配置文件还包含共享/特定字典分支、域条件、阈值类型、展开阶段数、共轭梯度步数和 BFGS 步数等消融开关。只有在命令中指定的变体才会执行。

### 7.3 Smoke test

Smoke test 仅用于小规模检查代码能否运行，不用于报告论文性能：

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

Smoke test 要求训练集和验证集样本上限均为正数。该模式可为调试临时绕过未完成的审计，但所得 checkpoint 和指标不得作为正式实验结果。

## 8. 模型评估

使用训练完成的 checkpoint 评估源域测试集和 PH2 外部测试集：

```bash
python scripts/evaluate.py \
  --checkpoint runs/full/seed_11/best.pt \
  --manifests manifests \
  --splits isic2017_test isic2018_test ph2_test \
  --out runs/full/seed_11/test_metrics
```

PH2 默认使用 `--ph2-token mean`，即训练后 ISIC2017 和 ISIC2018 源域 embedding 的均值。另一个选项 `--ph2-token domain` 使用数据加载器提供的域索引。当前代码的 `DOMAINS` 映射没有显式定义 `PH2`，因此 PH2 会回退到索引 0；在修正并验证域映射之前，不应将该选项理解为专门的 PH2 embedding。

保存输入图像、真实掩膜、预测掩膜和概率图：

```bash
python scripts/evaluate.py \
  --checkpoint runs/full/seed_11/best.pt \
  --manifests manifests \
  --save-predictions
```

评估时概率阈值为 0.5。`susd/metrics.py` 计算 Dice、IoU、HD95、ASD、Boundary F1、Sensitivity、Specificity、Accuracy 和 Thresholded IoU。HD95 和 ASD 的单位是调整后图像网格上的像素，而不是毫米。Boundary F1 使用 2 像素匹配容差。

评估完整模型的全部指定随机种子，并自动生成多种子汇总：

```bash
SUSD_SEEDS="11 22 33 44 55" bash scripts/run_experiments.sh eval
```

评估指定消融模型，并执行默认的 PH2 配对 Bootstrap 比较：

```bash
SUSD_SEEDS="11 22 33 44 55" \\
bash scripts/run_experiments.sh eval-ablate "A0_aligned A1_ista A2_lm A3_mnc A4_lm_mnc A5_ff_gate A6_gd_gate"
```

运行这些命令前，必须确保对应 checkpoint 已经存在于 `runs/` 目录下。

## 9. 多随机种子汇总与配对 Bootstrap 分析

每个随机种子完成 `scripts/evaluate.py` 后，程序会在对应的 `test_metrics/` 目录下生成 `summary.json` 和逐样本结果 `cases.csv`。

### 9.1 多随机种子的均值和样本标准差

汇总完整模型：

```bash
python scripts/summarize.py --run-root runs/full
```

汇总某个消融模型，例如：

```bash
python scripts/summarize.py --run-root runs/A4_lm_mnc
```

脚本读取 `seed_*/test_metrics/summary.json`，默认生成 `five_seed_summary.json`。其中标准差是**独立随机种子之间的样本标准差**，不是测试样本之间的标准差。

### 9.2 配对 seed-and-case Bootstrap

使用相同的留出测试样本，比较完整模型与一个消融模型：

```bash
python scripts/paired_bootstrap.py \\
  --full-root runs/full \\
  --ablation-root runs/A4_lm_mnc \\
  --dataset ph2_test \\
  --metric dice \\
  --repeats 2000 \\
  --seed 2026
```

支持的数据集参数为 `ph2_test`、`isic2017_test`、`isic2018_test` 和 `source_macro`；支持的指标为 `dice`、`iou`、`hd95`、`asd` 和 `boundary_f1`。至少需要两个共同完成测试的随机种子，并且脚本会检查每个种子、每个测试划分中的样本 ID 是否完全一致。

结果差值定义为 `full - ablation`。对于 Dice、IoU 和 Boundary F1，正值表示完整模型更好；对于 HD95 和 ASD，负值表示完整模型更好，因为这两个指标越低越好。脚本同时对随机种子和测试样本进行重采样，并报告百分位数 95% 置信区间。如果模型变体或假设是在查看测试分数后选择的，结果应视为探索性推断。

## 10. 消融配置

`configs/ablations.json` 定义了可用变体，例如：

| 变体 | 配置含义 |
|---|---|
| `full` | 完整 SUSD-BNet |
| `A0_aligned` | 关闭 SSUM 和边界门控 |
| `A1_ista` | 不使用 LM/MNC 的一阶更新，并关闭边界门控 |
| `A2_lm` | 使用 LM，不使用 MNC，并关闭边界门控 |
| `A3_mnc` | 使用 MNC，不使用 LM，并关闭边界门控 |
| `A4_lm_mnc` | 同时使用 LM 和 MNC，并关闭边界门控 |
| `A5_ff_gate` | 前馈边界门控 |
| `A6_gd_gate` | 梯度下降边界门控 |
| `A7_bfgs` | BFGS 边界门控 |
| `shared_only` / `specific_only` | 分别关闭一个字典分支 |
| `no_domain_condition` | 关闭域条件 |
| `scalar_threshold` | 使用标量阈值替代自适应阈值 |
| `T1` / `T3` | 调整稀疏展开阶段数 |
| `q1` / `q4` | 调整共轭梯度步数 |
| `J0` / `J1` / `J4` | 调整 BFGS 更新步数 |

Shell 脚本默认只执行 `A0_aligned` 至 `A6_gd_gate`；其他变体需要显式传入。

## 11. 当前公开版本的限制

本次上传的代码压缩包仅包含第 2 节列出的文件，**不包含**：

- ISIC 或 PH2 原始图像及掩膜；
- 生成后的 manifests 和 `train_stats.json`；
- SQLite 哈希缓存生成工具；
- 预训练模型权重；
- `scripts/benchmark_inference.py`、`scripts/param_breakdown.py` 和 `scripts/tune_lr.py`；
- `tests/` 测试目录。

因此：

1. 提供有效 manifests、状态为 `AUDITED` 的审计记录以及匹配的 `train_stats.json` 之前，训练无法启动。
2. `prepare_data.py` 需要兼容的预生成 SQLite 哈希缓存。
3. Shell 脚本中的 `eval` 和 `eval-ablate` 分支依赖当前仓库中包含的 `summarize.py` 和 `paired_bootstrap.py`；使用这些分支时应确保相关脚本仍位于 `scripts/` 目录。
4. 当前压缩包不分发预训练权重或实验 benchmark 结果。

明确列出这些限制，是为了避免让使用者误以为当前代码包已经能够一键复现论文中的全部实验表格。

## 12. License 与引用

本次提供的代码包中没有 `LICENSE` 文件。公开发布前，请确认代码版权归属并添加你有权采用的许可证。在添加许可证之前，不应默认该代码已经按照某种开源许可证授权。

论文正式发表后，请在此处补充完整论文引用和 DOI。

## 13. 联系方式

如有实现或复现方面的问题，请在公开代码仓库中提交 Issue，或联系论文通讯作者。
