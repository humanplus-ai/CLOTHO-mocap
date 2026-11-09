# 标定与 Unity 显示集成

本文记录标定/显示提交。当前统一推理入口和验证结果以 [README_INFERENCE.md](README_INFERENCE.md) 为准。

本分支基于 `codex/garment147-receiver`，在新旧串口协议接收集成之上加入根传感器朝向标定和 Unity 显示适配。
本次提交仅包含以下 4 个运行文件和本说明文件，不包含测试、缓存、日志、模型权重或 Unity 二进制程序。

| 文件 | 内容 |
| --- | --- |
| `online_fgp+LIP.py` | 接入标定朝向、显示高度、Unity 开关和连接管理；保存标定朝向配置 |
| `Socket/UDP.py` | 根朝向标定、Unity 轴角与数据包适配、连接超时和退出清理 |
| `Driver/driver.py` | 从项目目录定位并启动 `Unity_exe/global_exe/global1.exe` |
| `hardware_boot/imu_calibration.py` | 新增根据根 IMU 安装轴构造 SMPL 坐标系的计算 |

## 标定变化

- 新协议 `garment147` 的串口输入默认将腰部 IMU 局部 `-z` 轴作为身体前方。
- 旧协议 `legacy341` 和离线输入默认保留原有标定计算，也可以显式指定朝向。
- `--root-forward-axis` 支持 `x`、`-x`、`y`、`-y`、`z`、`-z`。负轴请使用等号形式，例如 `--root-forward-axis=-z`。
- 以世界坐标 `+Z` 为上方，将选定传感器轴投影到水平面建立身体朝向；选定轴接近竖直时报告错误。
- 这一变换作用于推理输入的旋转和加速度，不只是改变 Unity 画面的朝向。
- 继续使用原有站立标定流程、最近最多 60 帧的均值和传感器排序；标定记录额外保存 `root_forward_axis`。

## 显示变化

- 全局显示改用 `global_exe/global1.exe`，代替原来的 `SOLO/SOLO.exe`。
- 发送前对 24 个关节轴角的 X、Z 分量取反，不修改原始姿态张量。
- 全局显示数据格式为 `NE$72个轴角数值#3个位移数值@`，使用 `sendall` 发送。
- 取消默认增加 1 米的高度偏移，改为 `--unity-height-offset`，默认 `0`。
- Unity 连接及发送超时默认为 120 秒；正常退出时关闭连接并回收本程序启动的全局播放器进程。

## 启动

先在项目根目录准备原项目依赖、LIP/SMPL 等模型资源，以及完整的 `Unity_exe/global_exe` 播放器目录。播放器必须匹配上述数据格式和坐标约定。

新协议（未指定串口时自动查找 CH340）：

```powershell
python online_lip_garment.py
```

指定串口、波特率和标定朝向：

```powershell
python online_lip_garment.py --port COM4 --baud 460800 --root-forward-axis=-z
```

旧协议（默认使用原标定）：

```powershell
python online_lip_original.py
```

可选参数：

| 参数 | 作用 |
| --- | --- |
| `--unity-height-offset 1` | 显示高度额外增加 1 米 |
| `--unity-connect-timeout 120` | 设置 Unity 连接和发送超时，单位秒 |
| `--no-unity` | 运行接收、标定及推理，不启动或等待 Unity |
| `--unity-headless` | 以 `-batchmode -nographics` 启动播放器 |

当前直接运行 `online_fgp+LIP.py` 默认读取实时串口。离线输入使用 `--input offline --offline-path PATH`。
播放器若停留在 Configuration 界面，需要点击 Play 后建立连接。

## 验证范围

本地自动检查结果为 32 项通过、1 项真实采集测试因缺少数据跳过，运行文件语法检查通过。
检查覆盖新旧协议接收、标定坐标变换、Unity 数据格式、启动参数及连接清理；连接和播放器启动检查使用模拟对象。
本次未完成传感器、模型推理与 Unity 实机显示的端到端联调。测试文件仅保留在本地，不包含在本次提交中。
后续统一入口已集成 c129 和 CUDA Graph，见统一推理说明。
