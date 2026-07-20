# Foundation Garment Poser (FGP)

基于宽松服装 IMU 的实时全身动作捕捉。FGP 将服装动捕拆成两个阶段：

1. **IMU Canonicalization**：把含噪、可能缺失的宽松服装 IMU，规范化为干净、完整的 10 路紧贴式 IMU。
2. **Motion Reconstruction**：用紧贴式姿态估计器（GlobalPose / ASIP / LIP）从规范 IMU 重建全身姿态。

## 环境要求

- Python 3.10+
- PyTorch（建议 CUDA）
- `numpy`、`einops`、`timm`、`scipy`、`onnxruntime`、`numpy-quaternion`

> 所有脚本请在 `FGP/` 目录下运行（相对路径以此为根）。

## 目录结构

```text
FGP/
├── neural_backbone.py          # 规范化网络（Encoder + Canonicalizer）
├── train_ae.py                 # 预训练 Masked IMU Encoder
├── train_cano.py               # 训练 Canonicalizer
├── train_config.py             # 训练超参与数据路径
├── cano_eval.py                # 规范化离线评测
├── paths.py                    # 评测权重 / 数据路径
│
├── PoseReconstruction/         # 姿态重建模型
│   ├── GlobalPose_nets/        # GlobalPose
│   ├── asip_model.py           # ASIP
│   └── LIP_model.py            # LIP (BiPoser)
│
├── online_fgp+globalpose.py    # 实时：FGP + GlobalPose
├── online_fgp+asip.py          # 实时：FGP + ASIP
├── online_fgp+LIP.py           # 实时：FGP + LIP
│
├── hardware_boot/              # IMU 硬件接收（BNO085 / MTi / Noitom）
├── Socket/                     # UDP 与 Unity / 设备通信
├── Preprocess/                 # 姿态表示转换
├── Utils/config.py             # 设备布局、服装 IMU 顺序
├── config.py                   # 关节集、全局配置
│
├── articulate/ · carticulate/  # 运动学 / 物理依赖库
├── Aplus/                      # 训练工具
│
├── checkpoints/                # 权重（本地放置，默认不进 git）
├── models/                     # SMPL 资产（如 SMPL_male.pkl）
└── Unity_exe/                  # Unity 可视化包（本地）
```

## 快速开始

### 1. 准备本地权重与资源

下载并解压到项目根目录：

- **Checkpoints**（IMU Canonicalizer + 三个姿态重建模型）：[checkpoints.zip](https://www.dropbox.com/scl/fi/ammd22xtan9okwkb2mhxu/checkpoints.zip?rlkey=s8hzt6rrgqentmyop2tje1ndn&st=j2g9h5wg&dl=0)
- **Unity 可视化包**：[Unity_exe.zip](https://www.dropbox.com/scl/fi/vsx4ee8rmgt5yi76eepwm/Unity_exe.zip?rlkey=nt7jleqalzrz2n57a7f5c6v9k&st=r5kns5lh&dl=0)

目录结构：

```text
checkpoints/
  canonicalization/U100hL7.07h_residual.pth   # 规范化模型
  globalpose/weights.pt                        # GlobalPose
  asip/ASIP_20.pth  asip/spatial_prior_10imu.pt  asip/temporal_prior_f30.pt
  LIP/LIP_10_real_denoised_7.07_10imu_10.pth
models/SMPL_male.pkl
Unity_exe/
```

### 2. 运行实时动捕

```bash
cd FGP
python online_fgp+globalpose.py    # 默认下游模型
# python online_fgp+asip.py
# python online_fgp+LIP.py
```

实时流程：`hardware_boot` 采集 IMU → `RealtimeIMUDenoiser` 调用 `IMUCanonicalization` 规范化 → 下游模型估计姿态 → 经 `Socket` 推送到 Unity。

常用配置在各 `online_fgp+*.py` 顶部：

| 变量 | 说明 |
|------|------|
| `DENOISE_ENABLED` / `DENOISE_CKPT` | 是否启用规范化及权重路径 |
| `DENOISE_WINDOW_SIZE` | 滑窗长度（默认 30） |
| `Utils.config.device_config` | 服装 IMU 顺序与布局 |

## 训练

### Stage 1-A：预训练 Encoder（无监督）

```bash
cd FGP
# 1. 处理无监督训练数据（10IMU 真实 + AMASS 合成，生成 AE cache）
python process_data.py --task ae-all

# 2. 在 train_config.py 配置 AE_* 数据路径与超参后训练
python train_ae.py
```

> `process_data.py` 的 AE 任务可拆开运行：`--task ae-10imu`（真实 IMU）、`--task ae-amass`（AMASS 合成）。

### Stage 1-B：训练 Canonicalizer（有监督）

```bash
cd FGP
# 1. 由 pose 和 tran 生成 synthetic canonical IMU（vacc_10 / vrot_10）
python synth_vacc_vrot.py --all-categories --smpl models/SMPL_male.pkl

# 2. 处理有监督训练数据（noisy acc/rot + clean vacc/vrot -> cano cache）
python process_data.py --task cano --data-root /other/path --save-dir ../data

# 3. 配置 CANO_*（默认加载 Stage 1-A 的 Encoder）后训练
python train_cano.py

# 多卡（需 CANO_USE_DDP=True）
# torchrun --nproc_per_node=N train_cano.py
```

主要配置项（`train_config.py`）：

| 变量 | 说明 |
|------|------|
| `AE_CACHE_PATHS` / `CANO_TRAIN_CACHE_PATHS` | 训练数据 cache |
| `AE_SAVE_DIR` / `CANO_SAVE_DIR` | 权重输出目录 |
| `CANO_AE_CKPT_PATH` | 预训练 Encoder 路径 |
| `CANO_TRAIN_MODE` | `finetune` / `scratch` / `wo_condition` / `wo_encoder` |

## 评测

```bash
cd FGP
# 编辑 paths.py：WEIGHT_PATH、MODEL_SIZE、RUN_SETS
python cano_eval.py
```

> 若评测数据缺少 `vacc_10` / `vrot_10` 等 GT 量，先运行 `synth_vacc_vrot.py` 生成。

## 模型对照

| 模块 | 代码位置 |
|------|----------|
| Masked IMU Encoder | `neural_backbone.MaskedIMUAutoEncoder` |
| IMU Canonicalizer | `neural_backbone.IMUCanonicalization` |
| GlobalPose | `PoseReconstruction/GlobalPose_nets/full_GR_OV.py` |
| ASIP | `PoseReconstruction/asip_model.py` |
| LIP | `PoseReconstruction/LIP_model.py` |

每个 IMU 特征为 9 维（加速度 3 + 6D 旋转），规范布局固定 10 槽；实际可见传感器不足 10 个时按顺序对齐、缺失槽零填充。

## 说明

- 权重、Unity 包、数据集体积较大，默认由 `.gitignore` 排除，请按上文目录自行放置。
- 更换下游姿态模型只需切换对应的 `online_fgp+*.py` 入口。
