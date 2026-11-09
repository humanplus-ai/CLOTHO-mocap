# 五点预测集成

在已有串口接收、标定和 Unity 显示集成之上，加入当前研究项目的 epoch147 五点 GRU 推理。
后续已将 c129 和 CUDA Graph 接入统一入口，完整命令见 [README_INFERENCE.md](README_INFERENCE.md)。

## 启动

在本项目根目录运行，新协议示例：

```powershell
python online_lip_garment.py --port COM4 --baud 460800 --tran-profile fivepoint --print-prob
```

旧协议也可以选择五点模型：

```powershell
python online_lip_original.py --tran-profile fivepoint --print-prob
```

不传 `--tran-profile` 时继续使用 `current` 原双脚模型。`--stage-tran off` 与五点模式不能同时使用。
`--print-prob` 会逐帧打印概率、帧号、预热状态；需要测速时应关闭打印。
原有标定、Unity 高度和串口参数仍然可用。

## 输出约定

- 输入为 276 维特征，因果窗口 30 帧，频率 30 Hz，前 29 帧为预热。
- GRU 输出 9 个数：4 个速度分量与 5 个独立静止 logits。
- 五点顺序为 SMPL 关节 `(0, 10, 11, 22, 23)`，即骨盆、左脚、右脚、左手、右手。
- `stationary_prob` 和兼容字段 `contact_prob` 保留全部五点概率；静止概率不等同于地面接触概率。
- `foot_contact_prob` 只提取左右脚，原有脚底几何和平地修正继续使用这两项，不把骨盆或手部误作脚部。
- 原双脚权重仍以 6 输出布局严格加载，不补造额外三点概率。
- 五点模型的平地修正沿用旧配置，尚未针对新模型重新标定；这不是 c129 的五点物理约束。

## 文件与资源

修改运行文件：`online_fgp+LIP.py` 和 `stage_tran` 下的 `config.py`、`model.py`、`load.py`、
`contact_refiner.py`、`reliability.py`、`trajectory.py`、`stream.py`、`online_guarded.py`、`__main__.py`。

新增运行文件：`stage_tran/deployment.py`、`stage_tran/FIVEPOINT.json`。
部署清单会验证权重 SHA256、输入输出维度、关节顺序及帧率/窗口配置。

集成目录原先不包含 StageTran 权重；本次补齐以下本地运行资源：

- `stage_tran/weights/root_velocity_fivepoint_epoch147.pth`：五点模型。
- `stage_tran/weights/root_velocity.pth`：保留默认双脚模型可加载。
- `stage_tran/weights/foot_geometry.pth`：两种模式共同使用的几何修正权重。

完整在线推理仍需原项目的 LIP、FGP 和 `models/SMPL_male.pkl`，Unity 显示还需匹配的播放器。
当前本地集成目录已补齐这些运行资源；后续提交代码时应将大资源单独分发。
epoch147 的选择使用过 GreenOutfit 数据，不应视为独立最终测试结果。

`python -m stage_tran` 的张量回放入口也支持 `--tran-profile fivepoint`，输出中保留全部五点概率。
本地测试文件仅用于验证，不应纳入后续运行代码提交清单。
