# 集成文件清单

相对于用户提供的 ZIP baseline，累计整合接收、标定、五点预测、c129 与 CUDA Graph。
本清单按当前本地文件生成；没有执行 GitHub 提交。

## 修改的运行文件

| 文件 | 状态 |
| --- | --- |
| `Driver/driver.py` | 修改 |
| `Socket/UDP.py` | 修改 |
| `hardware_boot/receive_085_COM.py` | 修改 |
| `neural_backbone.py` | 修改 |
| `online_fgp+LIP.py` | 修改 |
| `stage_tran/__main__.py` | 修改 |
| `stage_tran/config.py` | 修改 |
| `stage_tran/contact_refiner.py` | 修改 |
| `stage_tran/load.py` | 修改 |
| `stage_tran/model.py` | 修改 |
| `stage_tran/online_guarded.py` | 修改 |
| `stage_tran/reliability.py` | 修改 |
| `stage_tran/stream.py` | 修改 |
| `stage_tran/trajectory.py` | 修改 |

## 新增的运行代码和部署配置

| 文件 | 状态 |
| --- | --- |
| `hardware_boot/imu_calibration.py` | 新增 |
| `hardware_boot/receive_085_legacy.py` | 新增 |
| `online_lip_garment.py` | 新增 |
| `online_lip_original.py` | 新增 |
| `stage_tran/FIVEPOINT.json` | 新增 |
| `stage_tran/deployment.py` | 新增 |
| `stage_tran/physics/MANIFEST.json` | 新增 |
| `stage_tran/physics/__init__.py` | 新增 |
| `stage_tran/physics/backend.py` | 新增 |
| `stage_tran/physics/client.py` | 新增 |
| `stage_tran/physics/worker.py` | 新增 |

## 冻结 c129 内部依赖

以下文件集中在物理模块内；保留成功版本的内部实现和哈希，不需要用户选择迭代入口。
其中 `.pyd` / `.dll` 是必要的 Windows 原生库，应单独规划二进制分发。

- `stage_tran/physics/c129/causal_arms147_v1.py`
- `stage_tran/physics/c129/causal_combo153_v1.py`
- `stage_tran/physics/c129/causal_compensation149_v1.py`
- `stage_tran/physics/c129/causal_foot_ik144_v1.py`
- `stage_tran/physics/c129/causal_limb_observation_v1.py`
- `stage_tran/physics/c129/causal_release146_v1.py`
- `stage_tran/physics/c129/causal_root148_v1.py`
- `stage_tran/physics/c129/clearance_release109_v1.py`
- `stage_tran/physics/c129/composition_provenance.json`
- `stage_tran/physics/c129/native_config.json`
- `stage_tran/physics/c129/nominal_motion104_v1.py`
- `stage_tran/physics/c129/persistent_clearance108_v1.py`
- `stage_tran/physics/c129/root_orientation_physics_v1.py`
- `stage_tran/physics/c129/skeleton.json`
- `stage_tran/physics/c129/sole_target105_v1.py`
- `stage_tran/physics/c129/surface_geometry105/__init__.py`
- `stage_tran/physics/c129/surface_geometry105/smpl.py`
- `stage_tran/physics/c129/surface_geometry105/so3.py`
- `stage_tran/physics/native/articulate/__init__.py`
- `stage_tran/physics/native/articulate/armature.py`
- `stage_tran/physics/native/articulate/evaluator.py`
- `stage_tran/physics/native/articulate/filter.py`
- `stage_tran/physics/native/articulate/math/__init__.py`
- `stage_tran/physics/native/articulate/math/angular.py`
- `stage_tran/physics/native/articulate/math/general.py`
- `stage_tran/physics/native/articulate/math/spatial.py`
- `stage_tran/physics/native/articulate/model.py`
- `stage_tran/physics/native/carticulate/__init__.py`
- `stage_tran/physics/native/carticulate/carticulate.pyd`
- `stage_tran/physics/native/carticulate/carticulate.pyi`
- `stage_tran/physics/native/carticulate/fmt.dll`
- `stage_tran/physics/native/carticulate/g2o_core.dll`
- `stage_tran/physics/native/carticulate/g2o_stuff.dll`
- `stage_tran/physics/native/carticulate/utils.py`
- `stage_tran/physics/native/net.py`

## 文档与忽略规则

- `.gitignore`（modified）
- `README.md`（modified）
- `README_CALIBRATION_UNITY.md`（added）
- `README_FIVEPOINT.md`（added）
- `README_INFERENCE.md`（added）
- `README_RECEIVER.md`（added）
- `stage_tran/README.md`（modified）
- `INTEGRATION_FILES.md`（本清单）

## 已补齐的本地大资源

- `checkpoints/canonicalization/U100hL7.07h_residual.pth`
- `checkpoints/LIP/LIP_10_real_denoised_7.07_10imu_10.pth`
- `models/SMPL_male.pkl`
- `stage_tran/weights/root_velocity.pth`
- `stage_tran/weights/root_velocity_fivepoint_epoch147.pth`
- `stage_tran/weights/foot_geometry.pth`
- `Unity_exe/global_exe/`（完整播放器及其数据目录）

这些资源从研究目录复制到本地集成目录；未修改原件，也不应随代码提交自动上传。

## 本地检查文件

整合时使用的 `tests/` 检查脚本已在提交前删除，不随本分支提交。
`.integration/` 保存本次检查报告和集成前的主文件备份；`logs/` 和物理 `.cache/` 是运行产物，已加入忽略规则。
