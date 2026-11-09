# Foundation Garment Poser (FGP)

统一实时/离线推理入口：请阅读 [README_INFERENCE.md](README_INFERENCE.md)。
使用 `online_lip_garment.py`，通过 `--trans current|c129` 选择位移处理，
CUDA Graph 已集成在 FGP、LIP 和 GRU 中，默认实时输入。

Serial receiver integration: see [README_RECEIVER.md](README_RECEIVER.md) for
garment147/legacy341 launch commands, compatibility and changed files.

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

### 当前 LIP 平移方案：online_guarded

`online_fgp+LIP.py` 已默认接入完整 `online_guarded`：V3 速度与接触预测、
脚部几何/接触高度校准、固定平面反馈、初始化超时回退和无效 IMU 姿态保持。
运行 `python "online_fgp+LIP.py"`；恢复旧入口使用 `--stage-tran off`。
要求 30 Hz 输入及平地假设。权重、接口、预热与 Unity 坐标约定见
[stage_tran/README.md](stage_tran/README.md)。ASIP/GlobalPose 入口未切换。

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

### 在线与离线的配对基线

`cano_baseline.py` 使用相同权重和输入逐窗口回放，无需传感器或 Unity：

```bash
python cano_baseline.py --root /path/to/evaluation/data \
  --checkpoint checkpoints/canonicalization/U100hL7.07h_residual.pth \
  --output logs/cano_baseline.json
python -m unittest test_cano_baseline -v
```

数据根目录可为单段动作或包含多段动作的目录，每段必须同时有
`acc.pt`、`rot.pt`、`vacc_10.pt`、`vrot_10.pt`。默认 B 模型、10 路输入，
按原评测规则去掉 11 路输入的第 6 路；少传感器布局需指定
`--imu-ids`，以及必要的 `--combo`，含义与 `paths.EVAL_SUITE` 一致。

默认窗口 30、离线步长 10；各方法仅统计相同目标帧 `[29, T-29)`，
避免预热、截短尾窗和未来不足造成不公平比较。输出 JSON 保存配置、
权重 SHA256、逐段及逐 IMU 结果，同时生成同名 Markdown 报告：

- `delay_0`：最近 30 帧只交付末帧，无未来、无 EMA。
- `delay_3/5/10/14`：相同 30 帧窗口中交付较早的目标帧，与该目标的 GT 对齐。
- `offline_single`：沿用离线窗口，对每帧选三角权重最大的一次预测；相同权重时选较早窗口，不看 GT。
- `offline_prefix`：保留上述窗口起点和目标位置，仅截掉目标之后的未来帧。
- `offline_overlap`：原 `cano_eval.py` 的三角权重重叠融合，在计分区间内等价。
- `causal_ema`：严格末帧输出再应用在线 EMA，默认旧输出权重 `0.08`，单独统计。

误差减少量按 `delay_0 -> offline_prefix -> offline_single -> offline_overlap`
拆成历史长度/位置、补充未来帧、重叠融合三项；三项相加等于总差距。
补充未来帧也会改变全局条件池化；融合可能包含比最大权重单窗口看得更远的预测，
因此不要把它解读为固定未来预算下的纯平均收益。
固定延迟曲线则是在长度不变时，用未来帧替换部分历史帧。

所有方法默认统一用 FP32、关闭 TF32、对输入旋转做在线同款归一化；
`--no-normalize-input` 可统一切到原离线输入口径。`--batch-size` 只批量处理
独立窗口，不扩大任何单个窗口的时间上下文，运行耗时不代表在线延迟。
本对照不验证数据是否独立于训练集。

### LIP 下游姿态配对评测

LIP 的两个 EasyLSTM 必须显式使用 `act_func="tanh"`，与 LIPN 训练和
`evaluation_10.py` 一致。旧在线拷贝写死 ReLU，即使权重严格加载成功也会产生错误结果；
激活层没有参数，不能通过检查 state_dict 是否匹配来发现此差异。

```bash
python lip_pose_baseline.py --root /path/to/evaluation/data \
  --output logs/lip_pose_baseline.json
python -m unittest test_lip_pose_baseline -v
```

额外需要每段的 `pose.pt`。评测使用当前在线 LIP 的输入打包、网络结构和隐藏状态初始化，
并在真实权重上验证整段推理与实际逐帧调用一致、截短未来不影响历史输出。
各方法从第 29 帧启动 LIP，计分区间同为 `[29, T-29)`，不平移预测或使用 GT 初始化。
比较严格在线、单窗口中部、截去未来的对应前缀、离线融合、当前在线 EMA、原始 IMU、GT IMU。

主要指标保留全部 24 个关节；MPJPE 单位 cm，仅对齐骨盆位置，角度为 FK 后全局关节旋转误差。
`local_*` 指双方根旋转设为单位阵后重新做 FK 的指标，不是局部关节旋转误差。
JSON 另外保存屏蔽末端等关节的兼容指标、逐关节误差、逐动作结果和权重 SHA256。
统计按有效帧数加权；GT IMU 仅为参考输入，不保证姿态误差为零。
本评测隔离 canonicalization 对 LIP 原始姿态的影响，不包含 stage_tran 的姿态修正、平移或 Unity 渲染。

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
