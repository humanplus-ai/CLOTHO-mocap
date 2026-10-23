# Stage Tran Training

These entry points reproduce the trainable parts of the FGP `online_guarded` path. Training is explicit; nothing runs on import or during online inference.

1. `build_cache` creates aligned sequence features and supervision.
2. `train_backbone` fine-tunes the causal root velocity/contact model from a 276-feature V3 checkpoint.
3. `train_v3` freezes that backbone and trains the reliability and long-context velocity residual heads.
4. `train_geometry` trains lower-body pose corrections and estimates the flat-floor height offset from training clips.

Every command writes to a new output folder. The deployed weights under `stage_tran/weights/` and `CURRENT.json` are never modified.

## Data Contract

Create a JSON manifest with person-disjoint `train` and `validation` arrays. Each entry is a clip directory. An optional `test` field is ignored by cache construction and is never loaded by these trainers.

Each clip must contain:

- `pose_base_lip.pt` (or the name passed to `--pose-name`): estimated local SMPL pose, `[T,24,3]` axis angles or `[T,24,3,3]` matrices.
- `acc_denoised_10_U100hL7.07h_residual.pt` (or `--acc-name`): gravity-removed, calibrated world acceleration in m/s^2, `[T,10,3]`. An 11-sensor array is accepted and its center slot is removed.
- `pose.pt`: ground-truth local SMPL pose in one of the same formats.
- `tran.pt`: ground-truth root translation `[T,3]`, metres, Y up.
- `joint.pt`: ground-truth world joints `[T,24,3]`.

All frames must be aligned at 30 Hz. Split by person before creating the manifest. GreenOutfit is reserved for final evaluation and is rejected from fitting splits.

```json
{
  "train": ["C:/data/subject_a/clip_001", "C:/data/subject_b/clip_014"],
  "validation": ["C:/data/subject_c/clip_002"],
  "test": ["C:/data/GreenOutfit/clip_001"]
}
```

## Run

Run these commands from the FGP project root. Set `--pose-name` or `--acc-name` if the prepared dataset uses different filenames.

```powershell
python -m stage_tran.training.build_cache `
  --manifest C:\data\stage_tran_split.json `
  --output outputs\stage_tran\sequences.pt `
  --smpl-model models\SMPL_male.pkl

python -m stage_tran.training.train_backbone `
  --checkpoint stage_tran\weights\root_velocity.pth `
  --sequence-cache outputs\stage_tran\sequences.pt `
  --output-dir outputs\stage_tran\backbone_run `
  --device cuda

python -m stage_tran.training.train_v3 `
  --checkpoint outputs\stage_tran\backbone_run\best.pth `
  --sequence-cache outputs\stage_tran\sequences.pt `
  --output-dir outputs\stage_tran\v3_run `
  --device cuda

python -m stage_tran.training.train_geometry `
  --sequence-cache outputs\stage_tran\sequences.pt `
  --root-checkpoint outputs\stage_tran\v3_run\best.pth `
  --smpl-model models\SMPL_male.pkl `
  --output-dir outputs\stage_tran\geometry_run `
  --device cuda
```

`train_backbone` fits velocity, contact, multi-horizon displacement and stationary-foot losses, selecting epochs with validation trajectory RMSE and contact F1. It also selects contact threshold and causal correction settings on validation. `train_v3` removes any existing reliability/residual heads from its initializer, preserves the root/contact backbone, then trains the 31-feature reliability head and long-context velocity residual. Position anchors remain disabled because they use future frames and are not part of online inference.

`train_geometry` selects identity, constant, or pose-conditioned lower-body corrections using validation only. It then replays the selected V3 model on stable training clips and estimates a plane offset from those clips. `height_calibration.json` reports the offset; fewer than ten usable clips is marked insufficient.

## Outputs And Promotion

- `backbone_run/best.pth`: fine-tuned root/contact checkpoint.
- `v3_run/best.pth`: checkpoint loadable by the existing Stage Tran loader.
- `geometry_run/geometry_selected.pth`: checkpoint loadable by `stage_tran.foot_geometry.load_geometry`.
- `geometry_run/height_calibration.json`: training-only flat-floor offset and provenance.

The current online package remains unchanged until a candidate has been evaluated on held-out clips and hardware playback. Promotion requires copying the selected checkpoints into a separate deployment candidate and updating the matching entries and SHA-256 values in `stage_tran/CURRENT.json`; also set `observer_settings.plane_offset_m` from the matching height calibration. Do not promote a geometry checkpoint whose height calibration reports `insufficient_training_clips`.

Dependencies are PyTorch, NumPy, and SciPy-compatible SMPL support from the FGP environment. `threadpoolctl` is optional. The training code does not import EgoGarment Stage A/B or the original research scripts.
