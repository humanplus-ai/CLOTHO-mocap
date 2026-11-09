# StageTran online_guarded

当前统一入口支持 `--trans current|c129` 和 `--tran-profile current|fivepoint`。
用法与本地验证见 [统一推理说明](../README_INFERENCE.md)。下文保留原平地方法说明。

Standalone deployment of the 2026-10-18 selected flat-floor method. The runtime
uses local files only and does not import EgoGarment, SLAM, research scripts,
viewers, or training datasets.

## FGP Entry

From the FGP directory, run:

```powershell
python "online_fgp+LIP.py"
```

This LIP entry enables `online_guarded` by default. Its existing sensor/offline
source, denoiser, and Unity transport settings still apply. For the previous
pose-only path:

```powershell
python "online_fgp+LIP.py" --stage-tran off
```

The full method requires a shared flat floor. The script makes that assumption
explicit in `STAGE_TRAN_ASSUME_FLAT_FLOOR = True`; use `--stage-tran off` for
stairs, slopes, or landings at different heights. ASIP and GlobalPose entry
scripts have not been switched: the selected geometry calibration was evaluated
with LIP poses.

## Included Method

1. Frozen V3 root velocity/contact model, 30-frame causal windows at 30 Hz.
2. Persistent long-context velocity residual and causal contact refinement.
3. Invalid-IMU detection and a bounded hold of the previous valid full pose.
4. Learned lower-body local rotations, capped at 5 degrees per joint.
5. Zero-shape SMPL FK and full-foot linear blend skinning.
6. Train-fitted contact-height offset (-0.01266142725944519 m).
7. Root-height/velocity-bias feedback with a persistent shared floor plane.
8. Three-second plane initialization deadline with permanent V3-root fallback
   for the sequence if no reliable early support is found.

`CURRENT.json` contains the frozen parameters and SHA-256 values. The two copied
weights are `weights/root_velocity.pth` (selected V3) and
`weights/foot_geometry.pth`. The existing `models/SMPL_male.pkl` is required.
Dependencies are PyTorch, NumPy, and SciPy (for the SMPL sparse regressor), already
used by FGP. No Linux installation paths are embedded in the runtime.

## Coordinate and State Contract

Inputs must be aligned at **30 Hz**: local SMPL matrices `[24,3,3]`, calibrated
SMPL-world acceleration `[10,3]` in m/s^2 with gravity removed, and IMU rotations
`[10,3,3]`. Use FGP's existing 10-slot order with the pelvis sensor last. Do not
divide the acceleration by 30 again. Other source rates must be resampled before
calling this package; the scheduler alone does not resample a recording.

The first 29 frames are warmup. Frame 29 is the scored translation origin; the
returned translation is zero before and at that origin. The plane observer starts
on frame 29, so its three-second deadline is measured from the scored origin.
All output translations are relative displacements in metres, with Y up.

Unity receives the corrected pose and translation. Old foot locking, forced
head/neck zeroing, and the 0.7 Z scale are bypassed in this mode. The existing
one-metre Unity height offset is kept as `STAGE_TRAN_UNITY_OFFSET`; it is a
constant display transform, not a measured floor alignment or part of the model.
To change display origin, change that constant. Pose/translation inference state
is reset together with LIP at calibration. A new sequence requires a full reset.

For a corrupt IMU packet, the integrated LIP entry skips its recurrent update,
holds the previous valid pose, and supplies the last valid acceleration to V3.
At most three consecutive packets may be held; an invalid first packet or longer
outage raises an error and requires restart/recalibration. This upstream guard
is an additional deployment precaution: the historical evaluation froze the
original upstream V3 trajectory. Numerical equivalence of this streaming port
to those saved results has not been established.

## Python API

```python
from stage_tran import OnlineGuarded

tracker = OnlineGuarded(assume_flat_floor=True, device="cuda")
result = tracker.step_with_pose_predictor(lip_predictor.step, acc_world, imu_rotation)
pose, translation = result["pose"], result["translation"]
# For an already computed local pose instead:
# result = tracker.update(pose_raw, acc_world=acc_world, imu_rotation=imu_rotation)
```

The pose callback returns `(pose, original_translation)`; its original translation
is replaced by StageTran's result. `result` also includes `translation_v3`,
`v_world` (the V3 velocity before floor feedback), `contact_prob`, `ready`,
`invalid_imu_held`, and `diagnostics`. Use `diagnostics['status']` to distinguish
`warming_up`, `initializing`, `tracking`, and `fallback_no_early_support`. In
fallback, only the root correction is disabled; geometry correction remains.

## Offline Replay

Replay already aligned local rotation matrices and denoised IMU without opening
hardware or Unity. Inputs include the 29 warmup frames and must start with a
valid packet. Output paths must be new:

```powershell
python -m stage_tran --pose pose_base_lip.pt --acc acc_denoised_10.pt --rot rot_denoised_10.pt --output output/online_guarded.pt --assume-flat-floor
```

The output contains every frame, with `ready` and `scoring_start=29` identifying
the scored interval. Saved `translation` has no Unity display offset. Previously
generated caches with invalid leading packets should be regenerated; this entry
does not silently trim inputs or alter their time alignment.

`cano_eval.py` also receives the positive overlap-add endpoint weights and
coverage check from the selected version, preventing newly exported offline
IMU boundary frames from becoming zero. Existing data files are not overwritten.

## Deployment Status

Weights were copied from the selected project version. This port has not been
run through tests, hardware/Unity playback, or a new accuracy evaluation. The
historical 46-clip height/trajectory scores are research results, not measured
accuracy or frame-rate guarantees for this Windows deployment.
