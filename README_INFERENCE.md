# 统一实时与离线推理

本目录在 ZIP baseline 上整合了接收协议、标定、Unity 显示、五点概率、c129 物理优化和 CUDA Graph。
主流程在原有 `online_fgp+LIP.py` 中；日常使用现有的 `online_lip_garment.py` 入口即可。
`online_lip_original.py` 保留为旧串口协议的便捷入口。这两个文件只选择协议，运行的是同一套主流程。

## 常用命令

先切换到本目录，使用安装了依赖的 Python：

```powershell
cd E:\fgp-trans\integration\receiver\CLOTHO-mocap-main
```

实时读取新协议，使用原 Trans（默认行为）：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py
```

实时读取新协议，使用五点概率和 c129 物理优化：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --trans c129
```

显式指定串口，以及打印五点静止概率：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --port COM4 --baud 460800 --trans c129 --print-prob
```

使用五点 GRU，但继续使用原 Trans 的脚底几何和平地修正：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --trans current --tran-profile fivepoint
```

旧串口协议同样可以使用 c129：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --protocol legacy341 --trans c129
```

离线推理（`D:\clips\walk` 替换为实际数据目录）：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --input offline --offline-path D:\clips\walk --trans c129
```

离线全速推理并保存结果，不启动 Unity：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --input offline --offline-path D:\clips\walk --trans c129 --fast --no-unity --output-dir logs\walk_c129
```

CPU / 普通推理对照：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --input offline --offline-path D:\clips\walk --trans current --device cpu --no-cuda-graph --no-unity --fast
```

CPU 路径可运行，但本机测试中的 FGP 完整链路不能达到 30 FPS。查看全部参数：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --help
```

## 选项与默认值

| 参数 | 默认行为 / 用途 |
| --- | --- |
| `--input serial` | 默认实时输入；`offline` 为离线推理 |
| `--protocol garment147` | 新协议；可选 `legacy341` 旧协议 |
| `--port COM4` | 不指定时自动查找首个 CH340 |
| `--trans current` | 原 Trans；选择 `c129` 启用物理优化 |
| `--tran-profile current` | 原双脚 GRU；`fivepoint` 为 epoch147 五点 GRU；c129 自动选择五点 |
| `--cuda-graph` | 默认启用 FGP/LIP/GRU 图加速；`--no-cuda-graph` 关闭 |
| `--device auto` | 自动选择 CUDA 或 CPU；也可显式指定 |
| `--unity` | 默认启动 Unity；`--no-unity` 关闭；`--unity-headless` 无图形启动 |
| `--root-forward-axis=-z` | 指定腰部安装朝向；新协议实时输入默认 `-z`，旧协议保留原标定 |
| `--unity-height-offset 0` | 显示高度偏移，默认不额外增加 1 米 |
| `--physics-python PATH` | c129 原生库所需 Python 3.8；自动向上查找 `.env-py38/python.exe` |
| `--record-inputs` | 保存标定后的模型输入，供同一入口离线回放 |
| `--max-frames N` | 限制输入帧数；0 为不限 |
| `--run-seconds N` | 按 30 Hz 换算输入帧数限制，不包含模型预热与标定 |
| `--output-dir PATH` | 必须为新目录；默认生成唯一日志目录 |

实时流程为加载模型与预热 → 自动寻找串口 → 等待上下衣数据 → 按 Enter → 5 秒站立标定 → 启动 Unity → 推理。
`--auto-calibrate` 可以省略 Enter，但仍需保持标定姿态。
串口线程退出、任一衣物持续无有效数据都会停止推理并记录错误，避免无限重复旧数据。

## 离线输入约定

程序自动识别三种格式，也可以通过 `--offline-format tensor|recording|raw` 指定。

1. **张量目录**：`acc.pt` 为 `[T,10,3]` 世界系去重力加速度，单位 m/s²；`rot.pt` 为 `[T,10,3,3]` 已标定旋转。
   兼容 11 路布局，会丢弃原来的第 6 路。无需 `pose.pt` 或 `tran.pt` 真值。数据应为标定后的、FGP 前的输入。
2. **录制目录**：兼容现有 `garment_model_inputs` 的 `metadata.json` 与 NPZ chunks，也支持本入口 `--record-inputs` 生成的目录。
   多次标定的片段之间会重置 FGP、LIP、GRU 和物理状态。
3. **原始文本**：`sensor_data.txt` 每行是时间字段、10/11 路加速度、10/11 路旋转矩阵；用开头最多 60 帧作标定均值。
   此数据应保持与原 baseline 相同的顺序及单位，标定姿态必须在文件开头。

张量和录制输入不会再次标定。所有离线输入均按已采样的帧顺序、固定 30 Hz 推理；不按原采集时间戳重采样。
`--fast` 只取消等待，不改变模型的 30 Hz 时间步。实时输入仍按原策略分别取上下衣最新帧。

## 推理与物理路径

共同前端：标定 IMU → 30 帧因果 FGP → LIP 姿态 → 30 帧 GRU。

- `current/current`：原双脚 GRU → 脚底几何修正 → 原平地位移观察器。
- `current/fivepoint`：五点 GRU → 同样的原平地修正，仅提取双脚槽位；原平地参数未针对五点模型重新标定。
- `c129/fivepoint`：五点 GRU 的速度、五点概率、LIP 姿态及当前去噪 IMU 旋转 → 冻结的 c129 物理与因果姿态修正。

五点顺序为骨盆、左脚、右脚、左手、右手，对应 SMPL `(0,10,11,22,23)`。静止概率不等同于地面接触概率。
c129 每个 30 Hz 输入做两个 60 Hz 物理子步，不读取未来帧。显示用平滑位移与原生物理反馈位移分别保存，避免平滑结果反馈污染求解器。
FGP 前 29 帧用于填充窗口，之后 GRU 再预热 29 帧；输出中的 `ready` 标识 GRU 是否就绪，原平地观察器另有初始化状态。

GPU 前端和物理消费使用容量为 2 的有序队列，逐帧处理，不丢弃排队的推理结果。
FGP 图加速在 `neural_backbone.py` 内；LIP 图加速在现有实时预测器内；GRU 图加速在 `stage_tran/model.py` 内。
GRU 的窗口网络放到 GPU 图中运行，特征构造及物理状态仍在 CPU。图捕获失败会回到普通推理，状态写入报告。

## 结果与本地资源

每次运行生成 `report.json` 和分块的 `predictions_000000.npz` 等文件，每块最多 300 帧，长时间实时运行不会无限累积全部结果到内存。
预测块包含 `source_frame`、`segment_id`、姿态、位移、全部静止概率、`ready`、状态和耗时。
开启 `--record-inputs` 时还会保存输入块，回放命令为：

```powershell
E:\fgp-trans\.env\python.exe online_lip_garment.py --input offline --offline-path logs\一次录制目录 --trans c129 --no-unity --fast
```

本地集成目录已经补齐原 FGP/LIP、StageTran 权重、SMPL 和完整 Unity 播放器，均从研究项目复制，未移动或删除源文件。
本机 Python 环境仍使用目录外现有 `.env` 与 `.env-py38`；代码不导入研究目录里的增量脚本。
c129 的 Python 3.8 原生依赖集中在 `stage_tran/physics`，其中 `carticulate.pyd` 和 DLL 为 Windows 运行资源。
冻结算法保留内部源文件名及 SHA256 清单，入口无需选择任何迭代脚本。

后续 GitHub 提交应单独审核运行代码和说明文件；测试、`.integration`、缓存、运行日志、模型与 Unity 大资源不应顺带提交。
完整改动清单见 [INTEGRATION_FILES.md](INTEGRATION_FILES.md)。

## 本地验证范围

- 本地自动测试共 51 项：50 项通过，1 项因缺少真实串口采集样本跳过；测试脚本不随本分支提交。
- 在 `150319_zkb_walk` 前 360 帧上，c129 整合版与原研究版 30 FPS 结果的姿态、位移、五点概率逐位一致。
- 新旧协议、标定、五点布局、离线输入、片段重置、物理反馈隔离等自动检查。
- 实际权重的 CUDA Graph 对照：FGP/LIP 本次样本最大差异为 0；原双脚和五点 GRU 最大差异分别约 `2.86e-6`、`2.38e-6`；LIP 重置后复现一致。
- 原生物理缓存 FK 与原实现的 8 组随机姿态逐位一致。
- 实际 180 帧离线 c129 推理成功；本机短片段按 30 Hz 节奏运行，预热后约 30 FPS。
- 原 Trans + 五点模型完成实际 Unity 客户端连接及发送；CPU 原双脚模型完成录制输入回放。

这些检查不等于真实传感器现场联调或 Unity 画面人工验收，也不保证其他设备和动作都能达到 30 FPS。
