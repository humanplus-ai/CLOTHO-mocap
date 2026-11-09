# FGP realtime ONNX 部署

此分支只整理运行依赖，入口为 `online_fgp+LIP_debug_onnx.py` 和
`online_fgp+LIP_realtime_onnx.py`。支持 CANO → LIP → StageTran GP → 原生物理求解，
30 Hz，ONNX Runtime CPU；无需 CUDA、训练数据或原始 `.pth`。

部署目标为 **Windows x64**。当前 `carticulate.pyd` 需要 **CPython 3.8 x64**；
主程序使用 Python 3.9，物理求解器由独立 Python 3.8 子进程运行。
Linux/macOS 需要重新编译 carticulate，不能直接使用随包的 Windows 二进制文件。

## 1. 获取代码和资源

```bat
git clone --branch fgp_realtime --single-branch https://github.com/humanplus-ai/CLOTHO-mocap.git
cd CLOTHO-mocap
```

将以下两个 ZIP **直接解压到仓库根目录**，保留内部相对路径。ZIP 另行传输，不存入 Git。
代码也有配套的 `fgp_realtime_code.zip`，没有 Git 时可先解压代码包。
可选的离线录制包也解压到仓库根目录，用于 debug 回放。

| 资源包 | 内容 | 用途 |
| --- | --- | --- |
| `fgp_realtime_weights.zip` | 两套完整 ONNX 目录、SMPL、物理缓存、carticulate `.pyd/.dll` | 两个入口均需要 |
| `fgp_realtime_viewers.zip` | `single_studio_exe`、`global_exe`、`michelle_exe`、`ybot_exe` 四套完整运行文件 | 默认单人、GT 对比、Michelle 和 YBot 显示 |
| `fgp_realtime_offline_data.zip`（可选） | BlueOutfit `session_20261018_152655` 的 `acc.pt/rot.pt/pose.pt/tran.pt` | 直接回放原 debug 脚本默认使用的录制，支持 GT 对比 |

解压后应有：

```text
models/
  onnx_s1/                    # cano.onnx, lip.onnx, gp.onnx, 初始状态和所有 JSON
  onnx_cano_s_ep120_fast/     # 第二套完整网络
  SMPL_male.pkl
carticulate/
  carticulate.pyd
  fmt.dll
  g2o_core.dll
  g2o_stuff.dll
stage_tran_gp/assets/dynamics_0e8c0bbbbc635dcb_002.npz
Unity_exe/
  single_studio_exe/FGPSingle.exe
  global_exe/global1.exe
  michelle_exe/FGPMichelle.exe
  ybot_exe/FGPYBot.exe
```

每套播放器的 `.exe`、对应 `_Data/`、`MonoBleedingEdge/` 和运行库都在包内。
Michelle/YBot 使用 `TuanjiePlayer.dll`，其余两套使用 `UnityPlayer.dll`；请解压完整目录。
更新旧部署时，同时更新分支代码（或代码 ZIP）和播放器 ZIP，使 `deployment_viewers.json` 与资源匹配。

两套 ONNX 都已包含 GP 和 LIP，以及 `lip_initial_states.npz`、`gp_initial_states.npz`。
**不需要再复制 CANO/LIP/GP 的 `.pth`**；JSON 和 NPZ 必须随 ONNX 一起保留。
目录名不能代替模型规格，运行时读取各目录的 `manifest.json`。
SMPL SHA256 必须为 `0e8c0bbbbc635dcb166ed29c303fb4bef16ea5f623e5a89263495a9e403575bd`。
SMPL 按原授权使用和传输，不随 Git 分支公开发布。

`onnx_s1` 的 GP 训练记录与包内 LIP 的来源哈希存在差异；
`onnx_cano_s_ep120_fast` 则与包内 CANO 来源哈希存在差异。代码会打印提示并继续运行，
与当前本机选择的导出权重一致；完整推理通过只说明可以运行，不说明新组合的精度已验证。

## 2. 安装环境

安装 Miniconda/Anaconda 后，在 **Anaconda Prompt / Miniconda Prompt** 中进入仓库：

```bat
install_windows.cmd
check_windows.cmd
```

安装脚本在仓库内创建 `.venv`（Conda Python 3.9）和 `.venv-physics`（Conda Python 3.8），
分别安装 CPU 版 Torch 2.8.0 / 2.0.1 及固定版本依赖。
检查脚本校验模型资源及四套播放器的 SHA256，并对两套 ONNX 分别运行 debug 和 realtime 推理链，
包含 GP 原生物理求解。合成输入仅用于安装检查，不衡量动作精度，也不会连接串口或启动 Unity。

如 DLL 加载失败，先检查 Python 必须是 64 位、物理环境必须是 3.8，且同目录四个二进制文件齐全；
目标机器还需 Microsoft Visual C++ 2015–2022 x64 运行库。

已有兼容环境可以直接使用，不必重复创建。两个环境分别按依赖文件安装，指定物理解释器：

```bat
set "STAGE_TRAN_GP_PHYSICS_PYTHON=C:\path\to\python38\python.exe"
python check_deployment.py --smoke --viewers
```

## 3. 实时运行

连接串口接收器，查看设备管理器中的实际 COM 号。默认协议 `ble_uart`，默认波特率 460800。

```bat
run_realtime.cmd --port COM6
```

根据提示站好 T-pose 并开始标定；自动倒计时可加 `--auto-calibrate`。
默认使用 `models/onnx_s1`。切换另一套网络：

```bat
run_realtime.cmd --port COM6 --onnx-dir models/onnx_cano_s_ep120_fast
```

默认播放器是 `single_global`。Michelle 和 YBot 已包含在同一个播放器 ZIP 中，可直接切换：

```bat
run_realtime.cmd --port COM6 --mode single_global_michelle
run_realtime.cmd --port COM6 --mode single_global_ybot
```

| `--mode` | 播放器 | 支持入口 |
| --- | --- | --- |
| `single_global` | `single_studio_exe/FGPSingle.exe` | realtime / debug |
| `single_global_michelle` | `michelle_exe/FGPMichelle.exe` | realtime / debug |
| `single_global_ybot` | `ybot_exe/FGPYBot.exe` | realtime / debug |
| `compare_global` | `global_exe/global1.exe` | debug GT 对比 |

运行期间不要让别的串口工具占用同一个 COM；首次启动时允许播放器在本机通信。

## 4. Debug 离线回放

已提供 `fgp_realtime_offline_data.zip`，包含完整的 15,338 帧 IMU 与配对 GT，未截取或修改。
解压到仓库根目录后，直接运行：

```bat
run_debug.cmd --offline-dir data/BlueOutfit/session_20261018_152655
```

按脚本 30 Hz 播放约 8 分 31 秒。检查前 180 帧且不打开 Unity：

```bat
run_debug.cmd --offline-dir data/BlueOutfit/session_20261018_152655 --headless --fast --max-frames 180
```

可追加 `--mode single_global_michelle` 或 `--mode single_global_ybot` 切换角色。
包内的 `OFFLINE_DATA_README.txt` 有完整命令；录制目录内 `offline_bundle.json` 提供文件 SHA256 和张量形状。

复制一段录制到目标机器。最少需要 `acc.pt`、`rot.pt`；如需 GT 对比再复制
`pose.pt`、`tran.pt`。输入为 30 Hz，已标定至训练坐标系、去除重力的世界加速度（m/s²）
和世界旋转矩阵；不能直接用未标定串口原始值。
支持 `acc: [T,10/11,3]` 或 `[T,10/11,3,1]`，`rot: [T,10/11,3,3]`。
11 IMU 输入会删除原始 slot 5，骨盆在最终 10 IMU 的末尾，顺序须与训练一致。

```bat
run_debug.cmd --offline-dir "D:\recordings\session_xxx"
run_debug.cmd --offline-dir "D:\recordings\session_xxx" --onnx-dir models/onnx_cano_s_ep120_fast
```

没有 GT 时自动只显示预测；有 GT 时使用 `global_exe/global1.exe` 对比。
指定 Michelle/YBot 时只显示预测角色，关闭 GT 对比：

```bat
run_debug.cmd --offline-dir "D:\recordings\session_xxx" --mode single_global_michelle
run_debug.cmd --offline-dir "D:\recordings\session_xxx" --mode single_global_ybot
```

不启动 Unity 的检查方式：

```bat
run_debug.cmd --offline-dir "D:\recordings\session_xxx" --headless --fast --max-frames 300
```

没有录制时，可先生成明确标记为合成数据的安装示例：

```bat
.venv\python.exe make_example.py
run_debug.cmd --headless --fast --max-frames 90
```

结果位于 `stage_tran_gp/results/debug_entry/`；可加
`--save-predictions "D:\output\new_predictions.npz"` 保存预测，输出文件必须尚不存在。

## 5. 性能和范围

默认 CANO/LIP 的 ONNX 线程数为 `min(12, CPU 逻辑核数)`，GP 为 1；
弱设备可试 `--onnx-threads 2` 或 `4`，实际能否达到 30 Hz 取决于目标 CPU。
CPU 推理仍使用 Torch 完成张量/坐标变换，因此需要安装 Torch。
此部署分支 CLI 仅开放 `--backend onnx` 和 `--translation-mode gp`，未打包其他训练及 legacy 模型。
网络前向、IMU 处理、循环状态、断流处理和 GP 物理算法沿用原运行代码。
