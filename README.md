# MSAC-Net：基于病灶语义对齐与校准反馈的多模态网络，用于预测乳腺癌 IHC 定义的 Luminal 状态

> **MSAC-Net: A Multimodal Network with Lesion Semantic Alignment and Calibration Feedback for Predicting Immunohistochemistry-Defined Luminal Status in Breast Cancer**
> 术前预测免疫组织化学（IHC）定义的 **Luminal / Non-luminal** 型乳腺癌，融合钼靶（MG，CC/MLO 双视图）、超声（US）与结构化临床变量，联合优化分类性能与置信度可靠性。

[![GitHub repo](https://img.shields.io/badge/GitHub-yueyuanli1%2FMSAC--Net-blue)](https://github.com/yueyuanli1/MSAC-Net)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 概述（Abstract）

乳腺癌治疗与预后高度依赖分子亚型，术前确定 Luminal 状态对制定个体化治疗方案尤为关键。现有单模态方法难以充分利用不同数据源中的互补信息，现有多模态融合方法在**跨模态特征交互、局部病灶表征和预测置信度可靠性**方面仍存在不足。

为此，本文提出 **MSAC-Net**，包含三个核心模块：

- **渐进式双向互学习注意力（PBMA, Progressive Bidirectional Mutual-learning Attention）**：通过双向稀疏掩码和两层级联的互学习块，实现 MG 与 US 之间由粗到细的 token 级交互，过滤冗余连接、降低计算量。
- **辅助语义对齐模块（ASAM, Auxiliary Semantic Alignment Module）**：利用分割掩码作为病灶锚点，将 MG / US 的 ROI 特征投影到共享语义空间，以余弦相似度损失约束配对病灶表征一致。
- **置信度校准反馈模块（CCFM, Confidence Calibration Feedback Module）**：在独立校准反馈集上估计分箱校准间隙，作为附加损失反馈至训练过程，实现分类性能与置信度可靠性的联合优化。

MSAC-Net 在中心 A 的 401 例患者上开发（患者级 5 折交叉验证），并在中心 B 的 174 例患者上独立测试（固定种子 47 划分为 5 个互斥子集，每名患者仅由一个中心 A 模型评估一次）：**内部 / 外部 AUC 分别为 0.8051 与 0.8092，ECE 分别为 12.20% 与 11.42%**，在分类性能与置信度校准指标上均取得具有竞争力的结果。

## 框架图

整体框架见 `fig/final-1.pdf`（MSAC-Net 网络结构）与 `fig/final-2.pdf`（多模态预测方法范式对比）。

```text
MG(CC/MLO) ─┐
US          ─┤── 骨干网络(ResNet-50) ──┐
分割掩码     ─┘  ROI 裁剪 + 特征门控     │
                                        ▼
                              PBMA（渐进式双向互学习注意力）
                                        │
                              ASAM（病灶级语义对齐）
                                        │
                              分类器 + CCFM（校准反馈）──► 预测 + 置信度
临床变量(年龄/绝经状态) ──────────────────┘
```

## 主要结果

**内部（中心 A，患者级 5 折，均值 ± 折间波动，单位 %，与论文 Table I 一致）：**

| 方法 | 模态 | AUC↑ | ACC↑ | REC↑ | PRE↑ | F1↑ | ECE↓ | MCE↓ | NLL↓ | Brier↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| CDLS [35] | MG+US+C | 79.78±4.08 | 77.80±5.29 | 77.06±8.64 | 58.34±7.97 | 65.68±7.71 | 15.80±1.78 | 39.43±19.07 | 54.83±4.02 | 36.13±3.62 |
| **Ours** | **MG+US+C** | **80.51±7.03** | **83.05±3.70** | **88.69±8.37** | **88.69±7.47** | **88.37±2.59** | **12.20±3.49** | **34.30±9.33** | **53.98±6.23** | **33.83±4.19** |

**外部（中心 B，5 个互斥子集，每名患者仅由一个中心 A 模型评估一次，均值 ± 子集间波动，单位 %，与论文 Table VI 一致）：**

| 方法 | 模态 | AUC↑ | ACC↑ | REC↑ | PRE↑ | F1↑ | ECE↓ | MCE↓ | NLL↓ | Brier↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| CDLS [35] | MG+US+C | 78.26±6.37 | 78.72±4.25 | 78.76±7.89 | 93.59±3.94 | 85.11±4.09 | 12.19±1.68 | 31.26±8.59 | 41.61±5.85 | 26.57±2.50 |
| **Ours** | **MG+US+C** | **80.92±4.27** | **80.47±3.20** | **80.24±6.84** | **94.39±3.06** | **86.43±3.22** | **11.42±2.45** | **24.90±5.06** | **39.44±3.45** | **25.28±1.08** |

> 完整对比表见论文 Table I–VII；消融（组件 / 模态 / 主干 / 校准方法）与复杂度分析详见论文。

## 数据集与数据划分协议

- **中心 A（开发队列）**：401 例（Luminal 286 / Non-luminal 115），采用**患者级 5 折交叉验证**。
- **中心 B（外部测试队列）**：174 例（Luminal 137 / Non-luminal 37），仅用于外部测试，不参与训练、调参或阈值确定。**外部协议**：使用固定随机种子 47 将中心 B 划分为 5 个互斥子集，每个子集由对应的中心 A 模型各评估一次，即每名患者仅被评估一次（与论文 Table VI 一致）。

每折划分如下（相对中心 A 全队列）：

| 集合 | 比例 | 用途 |
|---|---|---|
| 参数训练集 | 60% | 梯度更新（反向传播） |
| 校准反馈集 | 10% | 计算校准间隙与校准损失（**不参与梯度更新**） |
| 内部验证集 | 10% | 选择最佳 epoch、调整学习率、早停、确定分类阈值 |
| 外层测试集 | 20%（约 80 例） | **仅在模型、超参数和阈值锁定后**做该折的最终评价 |

**关键约束**：外层测试集在模型、超参数和阈值锁定前**不得访问**。

**正类定义**：`0 = Luminal`，`1 = Non-luminal`；REC（灵敏度）/SPE/PRE/F1/AUC 以 **Luminal（label 0）为正类**计算（与论文「临床信息加入主要提升敏感度、减少 Luminal 型假阴性」的表述一致），可通过 `--positive_label` 指定。

内部评价采用五折指标的均值 ± 折间波动（inter-evaluation variation，与论文报告口径一致）。

## 环境安装

```bash
conda env create -f environment.yml
conda activate mshf
```

或使用 pip：

```bash
pip install -r requirements.txt
```

主要依赖：PyTorch 2.10.0、torchvision 0.25.0、MONAI 1.5.2、timm 1.0.28、scikit-learn、opencv-python、SimpleITK、nibabel、tensorboard 等（详见 `requirements.txt`）。

> 说明：论文实验基于 **PyTorch 2.1.0 + NVIDIA Tesla V100**；本仓库 `requirements.txt` 为重跑环境（PyTorch 2.10.0）。如需严格复现论文环境，请安装 PyTorch 2.1.0。

## 数据准备

### 目录结构

在 `configs/config.yaml` 中配置数据路径：

```yaml
data_dir: "/path/to/data"
imgMG_dir: "mg_nii/mg_images_nii"      # MG 图像（CC/MLO）
maskMG_dir: "mg_nii/mg_masks_nii"      # MG 分割掩码
imgUS_dir: "us_nii/us_images_nii"      # US 图像
maskUS_dir: "us_nii/us_masks_nii"      # US 分割掩码
clinical_dir: "configs/clinical.json"  # 临床/标签信息
```

文件命名（`tumor_location` 记为 `loc`，`loc ∈ {0, 1}`）：

- MG CC：`{patient_id}_{loc*2+1}.nii.gz`
- MG MLO：`{patient_id}_{loc*2+2}.nii.gz`
- US：`{patient_id}_{loc+1}.nii.gz`

### clinical.json 格式

`configs/clinical.json` 为一个 JSON 数组，每个元素对应一位患者：

```json
[
  { "id": "P001", "label": 0, "age": 52, "menopausal_state": 1, "tumor_location": 0 }
]
```

- `label`：0 = Luminal，1 = Non-luminal。
- `age`：连续变量，仅用**对应训练折**的均值/标准差做标准化（避免数据泄漏）。
- `menopausal_state`：0/1 二分类变量。
- `tumor_location`：用于定位对应 MG/US 文件的标识。

> 说明：依据既有临床预后建模文献（论文 [26]），仅采用「年龄 + 绝经状态」作为模型输入的临床变量，与代码一致。`config.yaml` 中的 `diameter_mean` / `diameter_std` 字段当前未被使用，保留仅作记录。

### 预训练权重

主干网络默认使用 RadImageNet 预训练权重（ResNet-50 / DenseNet-121 / InceptionV3），需将权重放置到：

```
pretrained/RadImageNet_pytorch/{ResNet50,DenseNet121,InceptionV3}.pt
```

ViT-B/16 与 VGG16 使用 ImageNet 权重，路径分别通过环境变量 `VIT_PRETRAINED_WEIGHTS`、`VGG16_PRETRAINED_WEIGHTS` 指定（默认路径见 `src/models/MSHF_roi_consistency_progressive_sparse.py`）。

**权重不随本仓库提供**（单文件常超过 GitHub 100 MB 限制）。请用附带脚本从官方来源下载并自动放到上述路径：

```bash
python scripts/download_pretrained.py --all          # 下载全部主干权重
python scripts/download_pretrained.py --backbone ResNet50   # 仅下载某一个
python scripts/download_pretrained.py --all --verify        # 按记录的 SHA256 校验完整性
```

官方来源与许可：

| 主干 | 权重来源 | 官方链接 |
|---|---|---|
| ResNet-50 / DenseNet-121 / InceptionV3 | RadImageNet（Mei et al., *Radiology: Artificial Intelligence*, 2022） | https://github.com/BMEII-AI/RadImageNet （PyTorch 权重 Google Drive: https://drive.google.com/file/d/1RHt2GnuOYlc_gcoTETtBDSW73mFyRAtR/view ） |
| VGG16 | torchvision 官方 ImageNet 权重 | https://download.pytorch.org/models/vgg16-397923af.pth |
| ViT-B/16 | Google 官方 ImageNet-21k 权重（`.npz`） | https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz |

使用 RadImageNet 权重请引用 Mei et al. 2022；权重许可归各发布方所有，本仓库 MIT 许可仅覆盖代码。首次下载后脚本会打印每个文件的 SHA256，将其填入 `pretrained/sha256.json` 后即可用 `--verify` 校验。

若权重文件缺失，模型将回退到随机初始化并打印警告（不会崩溃）——**这会导致复现结果与论文不符，请务必下载后再训练**。

## 训练

完整模型（使用分割掩码 + 校准反馈）：

```bash
python src/train.py \
  --config_path configs/config.yaml \
  --use_seg \
  --loss_type ce \
  --modalities mg,us,clinical \
  --backbone ResNet50 \
  --num_epochs 50 \
  --num_folds 5 \
  --monitor_metric AUC_BACC \
  --threshold_strategy youden \
  --calibration_feedback_weight 2 \
  --overconfidence_weight 1 \
  --calibration_bins 5 \
  --output_root calibration
```

关键参数说明：

- `--num_folds 5`：患者级 5 折交叉验证（外层 80% / 20%）。
- `--use_seg`：启用分割掩码（ROI 裁剪 + 特征门控 + ASAM + ROI 一致性损失）。论文完整模型需开启。
- `--monitor_metric`：内部验证集上用于选择最佳 epoch 的指标。
- `--threshold_strategy youden`：在**内部验证集**上按 Youden 指数确定分类阈值；该阈值在测试集上锁定使用，测试集不重新计算阈值。
- `--calibration_feedback_weight 2` / `--overconfidence_weight 1`：CCFM 反馈损失权重，与论文一致（λ_CCFM = 2，γ_over = 1）。其余 CCFM 超参：τ = 0.8，λ_EMA = 0.8，w_over = 1.0，w_under = 0.25；病灶对齐损失权重 λ_align = 0.05。
- `--ccfm_bins 5`：CCFM 校准间隙分箱数（5 箱，[0.5, 1] 等宽，与论文 Eq.(8) / 算法 1 一致）。
- `--calibration_bins 5`：ECE/MCE 报告与可靠性图分箱数（[0,1] 等宽 5 箱，与论文 Fig. 6 一致）。
- 上述四个核心超参的 argparse 默认值已同步为论文/调参最优值（λ_CCFM=2、γ_over=1、5 箱），直接运行即为论文配置。

### 消融运行

通过开关各模块复现论文消融（Table III–V）：

- 关闭分割引导：去掉 `--use_seg`
- 关闭 CCFM：`--calibration_feedback_weight 0 --overconfidence_weight 0`
- 模态消融（Table IV）：`--modalities mg` / `us` / `mg,us` / `mg,clinical` / `us,clinical`
- 主干消融（Table II）：`--backbone DenseNet121` / `InceptionV3` / `VGG16` / `ViT-B_16`
- 损失消融：`--loss_type cb_focal`（类平衡 focal loss）

## 输出说明

训练结束后在 `--output_root/{时间戳}_{model}_{backbone}_{experiment_name}_KFold5/` 下生成：

- `fold_metrics.csv`：各折最终指标（基于锁定后的外层测试集）
- `summary_95ci.csv`：五折指标的均值与 95% 置信区间半宽
- `pooled_oof_metrics.csv/.txt`：合并五折外层测试预测的指标
- `fold_{i}/`：
  - `best_model.pth`：该折最优模型（内部验证集选出）
  - `epoch_metrics.csv`：逐 epoch 的训练 / 校准 / 内部验证指标
  - `best_metrics.txt`：内部验证集上的最优指标与阈值
  - `test_metrics.txt`：外层测试集上的最终锁定指标与阈值
  - `test_*`：外层测试集的校准 / 可靠性分析产物

## 项目结构

```text
MSAC-Net-main/
├── configs/
│   ├── config.yaml          # 数据路径与超参数
│   └── clinical.json        # 临床/标签信息（需自行准备，仓库不含真实数据）
├── src/
│   ├── train.py             # 主训练脚本（5 折 + 60/10/10/20 划分 + CCFM）
│   ├── external_validation.py  # 中心 B 外部测试：5 折模型软投票集成
│   ├── external_validation_five_subsets.py  # 中心 B 外部测试：论文 Table VI 五子集协议
│   ├── dataloader/
│   │   └── load_data.py     # MyDataset
│   ├── models/
│   │   └── MSHF_roi_consistency_progressive_sparse.py  # MSAC-Net 模型
│   └── plot_calibration_dca_roi_progressive_sparse.py  # 校准/可靠性/DCA 绘图
├── scripts/
│   └── download_pretrained.py  # 官方来源下载预训练权重 + SHA256 校验
├── pretrained/              # 权重（不随仓库提供，用脚本下载；含 sha256.json 模板）
├── docs/
│   └── roi_consistency_progressive_sparse_module.md
├── fig/                     # 论文插图（框架/可靠性/热力图，PDF）
├── portable_calibration.py  # ECE/MCE/NLL/Brier 与后处理校准方法
├── environment.yml
├── requirements.txt
├── LICENSE                  # MIT 许可证
└── README.md
```

## 与论文的对应关系 / 已知说明

- **中心 B 外部测试脚本有两个**，用途不同：
  - `src/external_validation.py`：对**全部**中心 B 患者做 5 折模型软投票集成评估（辅助参考）。
  - `src/external_validation_five_subsets.py`：**论文 Table VI 协议**——固定种子 47 将中心 B 划分为 5 个互斥子集，每个子集仅由对应的一个中心 A 模型评估一次，即每名患者只被评估一次；最终汇总 5 个子集的指标（均值 ± 波动）。核对论文外部结果请用此脚本：

    ```bash
    python src/external_validation_five_subsets.py \
      --checkpoint_root /path/to/training/output \
      --config_path configs/external_config.yaml \
      --backbone ResNet50 --modalities mg,us,clinical \
      --use_seg --calibration_bins 5 \
      --output_dir /path/to/results
    ```

    若掌握论文实际使用的患者→子集划分，可用 `--subsets_json` 提供精确分组（格式：子集编号 → 患者 ID 列表）以完全复现；未提供时按 seed 47 确定性划分并保存至输出目录的 `centerB_subsets.json`。
- 本仓库不提供一键运行脚本；请按「训练」一节给出的命令运行，参数已与论文设置对齐。
- **数据可用性**：受隐私与伦理限制，患者影像、分割掩码与临床数据不随本仓库公开；合理申请并经伦理审批后可向通讯作者获取。`configs/clinical.json` 等文件请按「数据准备」一节给出的格式自行准备（仓库不含真实数据）。
- 论文表 V 的 `NLL/BRIER` 为原始值 × 100 后以百分比展示，代码输出的 NLL/Brier 为原始数值，注意量纲换算。
- `fig/` 中部分插图的模块标签沿用了早期命名（如 "Anatomical…"、"ML Block"），以论文 Fig. 1–5 的命名为准，后续将更新。

## 引用（Citation）

如本工作对您有帮助，请引用：

```bibtex
@article{qin2026msac,
  title   = {MSAC-Net: A Multimodal Network with Lesion Semantic Alignment and Calibration Feedback for Predicting Immunohistochemistry-Defined Luminal Status in Breast Cancer},
  author  = {Qin, Feiwei and Li, Yueyuan and Jiang, Xinjie and Miao, Jingfang and Zhang, Yue and Wan, Xiang and Zhang, Lingyan and Wang, Changmiao},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  url     = {https://github.com/yueyuanli1/MSAC-Net}
}
```

## 致谢（Acknowledgement）

This work was supported by the Shenzhen Medical Research Fund (No. C2601016), the Guangxi Science and Technology Program (No. FN2504240022), the Fundamental Research Funds for the Provincial Universities of Zhejiang (No. GK259909299001-006), and the Guangdong Basic and Applied Basic Research Foundation (No. 2025A1515011617).

（本项目受深圳医学研究专项资金 No. C2601016、广西科技计划项目 No. FN2504240022、浙江省省属高校基本科研业务费 No. GK259909299001-006、广东省基础与应用基础研究基金 No. 2025A1515011617 资助。）
