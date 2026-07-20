"""
Build IMU training caches (submission_release).

Two tasks, selected via `--task`:

  cano      - 10IMU supervised random-mode cache (noisy acc/rot + clean vacc/vrot).
              Output: {name}_randommode_tightfull_*.pt  -> MaskedIMUCacheDatasetRandomMode.
              Each leaf directory should contain:
                noisy: acc.pt [T,10,3] (or [T,11,...]), rot.pt [T,10,3,3]
                clean: vacc_10.pt [T,10,3], vrot_10.pt [T,10,3,3]

  ae-10imu  - AE pretraining cache from 10IMU real (noisy, unsupervised, no clean GT).
  ae-amass  - AE pretraining cache from AMASS (synthetic, unsupervised, 60fps->30fps).
  ae-all    - run ae-10imu then ae-amass.
              Output: {name}_masked_mode{N}.pt (one per static mask mode) -> MaskedIMUCacheDataset.

Run:
  cd submission_release
  python process_data.py                      # default: cano
  python process_data.py --task ae-10imu
  python process_data.py --task ae-amass
  python process_data.py --task ae-all
  python process_data.py --task cano --data-root /other/path --save-dir ../data
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, TypedDict

import torch
from tqdm import tqdm

import train_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACC_SCALE = 30.0
FPS = 30
NUM_IMU = 10


class MaskPattern(TypedDict):
    mode: int
    vis_idx: List[int]
    mask_idx: List[int]


DEFAULT_10IMU_PATTERNS: List[MaskPattern] = [
    # [L_wrist, R_wrist, L_shank, R_shank, back, root] — 6 visible
    dict(mode=1, vis_idx=[0, 1, 5, 6, 4, 9], mask_idx=[2, 3, 7, 8]),
    # [L_wrist, R_wrist, back, root] — 4 visible
    dict(mode=2, vis_idx=[0, 1, 4, 9], mask_idx=[2, 3, 5, 6, 7, 8]),
    # [L_upper_arm, R_upper_arm, back, root] — 4 visible
    dict(mode=3, vis_idx=[2, 3, 4, 9], mask_idx=[0, 1, 5, 6, 7, 8]),
    # all 10 visible
    dict(mode=0, vis_idx=list(range(10)), mask_idx=[]),
    # [L_wrist, R_wrist, root] — 3 visible
    dict(mode=4, vis_idx=[0, 1, 9], mask_idx=[2, 3, 4, 5, 6, 7, 8]),
    # 8 visible (wrists + upper arms + back + shanks + root)
    dict(mode=5, vis_idx=[0, 1, 2, 3, 4, 5, 6, 9], mask_idx=[2, 3, 4, 5, 6, 7, 8]),
]


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def rotation_matrix_to_r6d(r: torch.Tensor) -> torch.Tensor:
    """[N,3,3] -> [N,6] (first two columns, flattened)."""
    r = r.reshape(-1, 3, 3)
    return r[:, :, :2].transpose(1, 2).contiguous().reshape(-1, 6)


def _pack_features(acc: torch.Tensor, rot: torch.Tensor, acc_scale: float) -> torch.Tensor:
    """Pack [acc(3), rot_r6d(6)] -> [L,K,9]. Used for both input and target."""
    acc = acc.float() / acc_scale
    length, num_imu = acc.shape[0], acc.shape[1]
    rot_r6d = rotation_matrix_to_r6d(rot.reshape(-1, 3, 3)).reshape(length, num_imu, 6)
    return torch.cat([acc, rot_r6d], dim=-1)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _list_leaf_dirs(root: str, data_type: str = "all") -> List[str]:
    """Collect sorted leaf directories; filter by substring when data_type != 'all'."""
    leafs: List[str] = []
    for walk_root, dirs, _ in os.walk(root):
        if dirs:
            continue
        if data_type == "all" or walk_root.find(data_type) >= 0:
            leafs.append(walk_root)
    leafs.sort()
    return leafs


def _resolve_imu_paths(dir_path: str, load_clean: bool, imu_num: int) -> tuple[str, str]:
    if load_clean:
        suffix = "_10" if imu_num == 10 else ""
        acc_name, rot_name = f"vacc{suffix}.pt", f"vrot{suffix}.pt"
    else:
        acc_name, rot_name = "acc.pt", "rot.pt"
    return os.path.join(dir_path, acc_name), os.path.join(dir_path, rot_name)


def _drop_slot5_if_11(acc: torch.Tensor, rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if acc.shape[1] == 11:
        acc = torch.cat([acc[:, :5], acc[:, 6:]], dim=1)
        rot = torch.cat([rot[:, :5], rot[:, 6:]], dim=1)
    return acc, rot


def _load_one_sequence(
    dir_path: str,
    *,
    load_clean: bool,
    imu_num: int,
    acc_clamp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    acc_path, rot_path = _resolve_imu_paths(dir_path, load_clean, imu_num)
    if not os.path.isfile(acc_path) or not os.path.isfile(rot_path):
        raise FileNotFoundError(f"missing IMU files in {dir_path}: {acc_path}, {rot_path}")

    acc = torch.load(acc_path, map_location="cpu").float()
    rot = torch.load(rot_path, map_location="cpu").float()
    if acc.ndim == 3 and acc.shape[-1] == 1:
        acc = acc.squeeze(-1)

    acc, rot = _drop_slot5_if_11(acc, rot)
    if acc.shape[0] != rot.shape[0]:
        raise ValueError(
            f"length mismatch in {dir_path}: acc T={acc.shape[0]} rot T={rot.shape[0]}"
        )
    if acc.shape[1] != imu_num:
        raise ValueError(
            f"expected {imu_num} IMUs in {dir_path}, got acc.shape={tuple(acc.shape)}"
        )

    acc = torch.clamp(acc, min=-acc_clamp, max=acc_clamp)
    rot = rot.reshape(acc.shape[0], imu_num, 3, 3)
    return acc, rot


def load_imu_dataset(
    folder_path: str,
    *,
    load_clean: bool = False,
    imu_num: int = NUM_IMU,
    data_type: str = "all",
    acc_clamp: float = 60.0,
) -> Dict[str, torch.Tensor | List[int]]:
    """
    Walk leaf folders and concatenate IMU sequences.

    Returns dict with:
        acc:          [L, K, 3]
        rot:          [L, K, 3, 3]
        seq_len_list: per-sequence frame counts
    """
    leaf_paths = _list_leaf_dirs(folder_path, data_type=data_type)
    if not leaf_paths:
        raise ValueError(f"No leaf folders found under {folder_path!r}")

    acc_chunks: List[torch.Tensor] = []
    rot_chunks: List[torch.Tensor] = []
    seq_len_list: List[int] = []

    for dir_path in leaf_paths:
        acc, rot = _load_one_sequence(
            dir_path, load_clean=load_clean, imu_num=imu_num, acc_clamp=acc_clamp,
        )
        acc_chunks.append(acc)
        rot_chunks.append(rot)
        seq_len_list.append(acc.shape[0])

    acc = torch.cat(acc_chunks, dim=0)
    rot = torch.cat(rot_chunks, dim=0)

    kind = "clean" if load_clean else "noisy"
    hours = round(acc.shape[0] / FPS / 3600, 2)
    print(
        f"[load_imu_dataset] {kind}: seqs={len(seq_len_list)} "
        f"frames={acc.shape[0]} (~{hours}h) from {folder_path}"
    )
    return {"acc": acc, "rot": rot, "seq_len_list": seq_len_list}


# ---------------------------------------------------------------------------
# Cache export
# ---------------------------------------------------------------------------

def make_randommode_cache(
    acc_loose: torch.Tensor,
    rot_loose: torch.Tensor,
    save_dir: str,
    seq_len_list: List[int],
    patterns: List[MaskPattern],
    dataset: Optional[str] = None,
    acc_tight: Optional[torch.Tensor] = None,
    rot_tight: Optional[torch.Tensor] = None,
    use_clean_as_full: bool = False,
    acc_scale: float = ACC_SCALE,
    fps: int = FPS,
) -> str:
    """
    Save one random-mode cache file.

    Runtime masking (choosing among patterns) is done in Dataset.__getitem__.
    """
    os.makedirs(save_dir, exist_ok=True)

    x_in = _pack_features(acc_loose, rot_loose, acc_scale)

    if use_clean_as_full:
        if acc_tight is None or rot_tight is None:
            raise ValueError("use_clean_as_full=True but acc_tight/rot_tight is None")
        x_full = _pack_features(acc_tight, rot_tight, acc_scale)
        if x_full.shape[0] != x_in.shape[0]:
            raise ValueError(
                f"Clean/noisy length mismatch: noisy L={x_in.shape[0]} vs clean L={x_full.shape[0]}"
            )
    else:
        x_full = x_in

    out = {
        "x_in": x_in,
        "x_full": x_full,
        "vis_ids": torch.arange(NUM_IMU, dtype=torch.long),
        "pad_mask": torch.zeros(NUM_IMU, dtype=torch.bool),
        "patterns": patterns,
        "random_mode": True,
        "dataset": dataset,
        "acc_scale": float(acc_scale),
        "x_full_is_clean": bool(use_clean_as_full),
        "fps": int(fps),
    }

    data_hour = round(len(acc_loose) / fps / 3600, 2)
    name = dataset or "data"
    suffix = "tightfull" if use_clean_as_full else "loosefull"
    save_path = os.path.join(save_dir, f"{name}_randommode_{suffix}_{data_hour}h.pt")
    torch.save(out, save_path)
    print(f"[cache] Saved random-mode cache to: {save_path} (random_mode=True)")
    return save_path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def process_data(
    data_root: str,
    save_dir: str,
    dataset_name: str = "10IMU",
    patterns: Optional[List[MaskPattern]] = None,
    acc_scale: float = ACC_SCALE,
    fps: int = FPS,
    data_type: str = "all",
) -> str:
    """Build one 10-IMU random-mode cache from noisy acc/rot and clean vacc/vrot."""
    print("------------- process 10IMU data ------------------")

    loose = load_imu_dataset(data_root, load_clean=False, imu_num=NUM_IMU, data_type=data_type)
    tight = load_imu_dataset(data_root, load_clean=True, imu_num=NUM_IMU, data_type=data_type)

    if loose["seq_len_list"] != tight["seq_len_list"]:
        raise ValueError("loose/tight seq_len_list mismatch")

    print(f"loose acc shape: {tuple(loose['acc'].shape)}")

    return make_randommode_cache(
        acc_loose=loose["acc"],
        rot_loose=loose["rot"],
        acc_tight=tight["acc"],
        rot_tight=tight["rot"],
        seq_len_list=loose["seq_len_list"],
        patterns=patterns or DEFAULT_10IMU_PATTERNS,
        use_clean_as_full=True,
        fps=fps,
        acc_scale=acc_scale,
        save_dir=save_dir,
        dataset=dataset_name,
    )


# ===========================================================================
# AE pretraining data processing
# ===========================================================================
# Builds per-mode static-mask caches for MaskedIMUAutoEncoder pretraining.
# Two unsupervised sources (target == input, no clean GT):
#   - 10IMU real (noisy acc.pt / rot.pt under leaf folders)
#   - AMASS synthetic (vacc.pt / vrot.pt, list of per-seq tensors @ 60fps)
# Output: {dataset}_masked_mode{N}.pt for each mode, consumed by
#         MaskedIMUCacheDataset (sequence-format cache).

class AEMaskPattern(TypedDict, total=False):
    """Mask pattern for AE pretraining caches.

    Fixed patterns set sensors at `mask_idx` to zero; the random pattern
    (random_mask=True) keeps the full input and defers masking to runtime.
    """
    mode: int
    vis_idx: List[int]
    mask_idx: List[int]
    random_mask: bool
    mask_pool: List[int]
    min_mask: int
    max_mask: int


DEFAULT_AE_PATTERNS: List[AEMaskPattern] = [
    # 6 visible: [L_wrist, R_wrist, L_shank, R_shank, back, root]
    dict(mode=1, vis_idx=[0, 1, 5, 6, 4, 9], mask_idx=[2, 3, 7, 8]),
    # 4 visible: [L_wrist, R_wrist, back, root]
    dict(mode=2, vis_idx=[0, 1, 4, 9], mask_idx=[2, 3, 5, 6, 7, 8]),
    # 4 visible: [L_upper_arm, R_upper_arm, back, root]
    dict(mode=3, vis_idx=[2, 3, 4, 9], mask_idx=[0, 1, 5, 6, 7, 8]),
    # all 10 visible
    dict(mode=0, vis_idx=list(range(10)), mask_idx=[]),
    # 3 visible: [L_wrist, R_wrist, root]
    dict(mode=4, vis_idx=[0, 1, 9], mask_idx=[2, 3, 4, 5, 6, 7, 8]),
    # 8 visible (wrists + upper arms + back + shanks + root)
    dict(mode=5, vis_idx=[0, 1, 2, 3, 4, 5, 6, 9], mask_idx=[2, 3, 4, 5, 6, 7, 8]),
    # random mask: runtime masking, no zeroing here
    dict(mode=6, mask_idx=None, random_mask=True,
         mask_pool=list(range(10)), min_mask=0, max_mask=7),
]


def _get_seq_subset_from_tensor(
    acc: torch.Tensor,
    rot: torch.Tensor,
    seq_len_list: List[int],
    ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly keep a `ratio` fraction of full sequences from a concatenated tensor."""
    num_seqs = len(seq_len_list)
    num_to_keep = max(1, int(num_seqs * ratio))
    keep_indices = torch.randperm(num_seqs)[:num_to_keep].tolist()
    offsets = [0] + torch.cumsum(torch.tensor(seq_len_list), dim=0).tolist()[:-1]

    sel_acc, sel_rot = [], []
    for idx in keep_indices:
        start = offsets[idx]
        end = start + seq_len_list[idx]
        sel_acc.append(acc[start:end])
        sel_rot.append(rot[start:end])
    return torch.cat(sel_acc, dim=0), torch.cat(sel_rot, dim=0)


def load_amass_dataset(
    data_root: str,
    *,
    downsample_step: int = 2,
    acc_clamp: float = 60.0,
    imu_num: int = NUM_IMU,
) -> Dict[str, torch.Tensor | List[int]]:
    """Load AMASS vacc.pt / vrot.pt (lists of per-seq tensors, 60fps).

    Downsamples by `downsample_step` (default 2 -> 30fps), concatenates all
    sequences, and returns the same dict shape as `load_imu_dataset`.
    """
    acc_path = os.path.join(data_root, "vacc.pt")
    rot_path = os.path.join(data_root, "vrot.pt")
    if not os.path.isfile(acc_path) or not os.path.isfile(rot_path):
        raise FileNotFoundError(f"missing AMASS files: {acc_path}, {rot_path}")

    acc_list = torch.load(acc_path, map_location="cpu", weights_only=True)
    rot_list = torch.load(rot_path, map_location="cpu", weights_only=True)
    if len(acc_list) != len(rot_list):
        raise ValueError(f"AMASS acc/rot length mismatch: {len(acc_list)} vs {len(rot_list)}")

    acc_chunks, rot_chunks, seq_len_list = [], [], []
    for acc, rot in tqdm(zip(acc_list, rot_list), total=len(acc_list), desc="AMASS downsample"):
        acc = acc[::downsample_step].float().contiguous()
        rot = rot[::downsample_step].float().contiguous()
        if acc.ndim == 3 and acc.shape[-1] == 1:
            acc = acc.squeeze(-1)
        acc, rot = _drop_slot5_if_11(acc, rot)
        if acc.shape[1] != imu_num:
            raise ValueError(f"expected {imu_num} IMUs, got acc.shape={tuple(acc.shape)}")
        acc = torch.clamp(acc, min=-acc_clamp, max=acc_clamp)
        rot = rot.reshape(acc.shape[0], imu_num, 3, 3)
        acc_chunks.append(acc)
        rot_chunks.append(rot)
        seq_len_list.append(acc.shape[0])

    acc = torch.cat(acc_chunks, dim=0)
    rot = torch.cat(rot_chunks, dim=0)
    hours = round(acc.shape[0] / FPS / 3600, 2)
    print(
        f"[load_amass_dataset] seqs={len(seq_len_list)} "
        f"frames={acc.shape[0]} (~{hours}h) from {data_root}"
    )
    return {"acc": acc, "rot": rot, "seq_len_list": seq_len_list}


def make_ae_masked_cache(
    acc: torch.Tensor,
    rot: torch.Tensor,
    save_dir: str,
    dataset: Optional[str] = None,
    *,
    patterns: Optional[List[AEMaskPattern]] = None,
    acc_scale: float = ACC_SCALE,
) -> List[str]:
    """Save per-mode static-mask caches for AE pretraining (unsupervised, target == input).

    For each pattern in `patterns`, writes
    `{dataset}_masked_mode{N}.pt` containing:
      - x_in:        packed input [L, 10, 9]
      - x_vis:       x_in with masked sensors zeroed (fixed) / x_in (random)
      - x_full:      packed target (== x_in, unsupervised reconstruction)
      - vis_ids / masked_sensor_mask
      - random_mask meta (mask_pool / min_mask / max_mask) for mode 6

    Consumed by `MaskedIMUCacheDataset` (sequence-format cache).
    """
    os.makedirs(save_dir, exist_ok=True)
    patterns = patterns if patterns is not None else DEFAULT_AE_PATTERNS

    x_in = _pack_features(acc, rot, acc_scale)
    x_full = x_in

    name = dataset or "data"
    save_paths: List[str] = []

    for pat in patterns:
        if pat.get("random_mask", False):
            x_vis = x_in
            masked_sensor_mask = torch.zeros(NUM_IMU, dtype=torch.float32)
        else:
            mask_idx = pat["mask_idx"]
            x_vis = x_in.clone()
            if len(mask_idx) > 0:
                x_vis[:, mask_idx, :] = 0.0
            masked_sensor_mask = torch.zeros(NUM_IMU, dtype=torch.float32)
            if len(mask_idx) > 0:
                masked_sensor_mask[mask_idx] = 1.0

        out = {
            "x_full": x_full,
            "x_vis": x_vis,
            "x_in": x_in,
            "vis_ids": torch.arange(NUM_IMU, dtype=torch.long),
            "masked_sensor_mask": masked_sensor_mask,
            "random_mask": bool(pat.get("random_mask", False)),
            "mask_pool": pat.get("mask_pool", None),
            "min_mask": pat.get("min_mask", None),
            "max_mask": pat.get("max_mask", None),
        }

        save_path = os.path.join(save_dir, f"{name}_masked_mode{pat['mode']}.pt")
        torch.save(out, save_path)
        save_paths.append(save_path)
        print(f"[ae-cache] mode{pat['mode']} -> {save_path}")

    return save_paths


def process_ae_10imu(
    data_root: str,
    save_dir: str,
    dataset_name: str = "real",
    *,
    patterns: Optional[List[AEMaskPattern]] = None,
    acc_scale: float = ACC_SCALE,
    data_type: str = "all",
    keep_ratio: float = 1.0,
) -> List[str]:
    """Build AE pretraining caches from 10IMU real (noisy, unsupervised).

    Walks leaf folders (acc.pt / rot.pt), optionally subsamples whole sequences,
    and writes per-mode static-mask caches. Target == input (no clean GT).
    """
    print("------------- process AE 10IMU (real, unsupervised) ------------------")

    ds = load_imu_dataset(data_root, load_clean=False, imu_num=NUM_IMU, data_type=data_type)
    acc, rot = ds["acc"], ds["rot"]
    if keep_ratio < 1.0:
        acc, rot = _get_seq_subset_from_tensor(acc, rot, ds["seq_len_list"], ratio=keep_ratio)

    print(f"10IMU AE acc shape: {tuple(acc.shape)}")
    return make_ae_masked_cache(
        acc=acc,
        rot=rot,
        save_dir=save_dir,
        dataset=dataset_name,
        patterns=patterns,
        acc_scale=acc_scale,
    )


def process_ae_amass(
    data_root: str,
    save_dir: str,
    dataset_name: str = "amass_wo_w",
    *,
    patterns: Optional[List[AEMaskPattern]] = None,
    acc_scale: float = ACC_SCALE,
    downsample_step: int = 2,
    keep_ratio: float = 1.0,
) -> List[str]:
    """Build AE pretraining caches from AMASS (synthetic, unsupervised).

    Loads vacc.pt / vrot.pt (lists, 60fps), downsamples to 30fps, optionally
    subsamples whole sequences, and writes per-mode static-mask caches.
    Target == input.
    """
    print("------------- process AE AMASS (synthetic, unsupervised) ------------------")

    ds = load_amass_dataset(data_root, downsample_step=downsample_step)
    acc, rot = ds["acc"], ds["rot"]
    # AMASS keeps the per-seq list internally only during load; subsampling on the
    # concatenated tensor via seq_len_list is equivalent to the original list-based subsample.
    if keep_ratio < 1.0:
        acc, rot = _get_seq_subset_from_tensor(acc, rot, ds["seq_len_list"], ratio=keep_ratio)

    print(f"AMASS AE acc shape: {tuple(acc.shape)}")
    return make_ae_masked_cache(
        acc=acc,
        rot=rot,
        save_dir=save_dir,
        dataset=dataset_name,
        patterns=patterns,
        acc_scale=acc_scale,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build IMU training caches")
    parser.add_argument(
        "--task",
        type=str,
        default="cano",
        choices=["cano", "ae-10imu", "ae-amass", "ae-all"],
        help=(
            "cano      : 10IMU supervised random-mode cache (noisy + clean)\n"
            "ae-10imu  : AE pretraining cache from 10IMU real (noisy, unsupervised)\n"
            "ae-amass  : AE pretraining cache from AMASS (synthetic, unsupervised)\n"
            "ae-all    : run ae-10imu then ae-amass"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root folder for sequences (defaults from train_config based on --task)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Output directory for .pt cache (defaults from train_config based on --task)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Cache name prefix (defaults from train_config based on --task)",
    )
    parser.add_argument("--data-type", type=str, default="all",
                        help="Filter leaf paths by substring (cano / ae-10imu only)")
    parser.add_argument("--acc-scale", type=float, default=ACC_SCALE)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--keep-ratio", type=float, default=1.0,
                        help="Fraction of whole sequences to keep (AE tasks only)")
    parser.add_argument("--amass-downsample-step", type=int, default=2,
                        help="AMASS frame stride (2 -> 30fps from 60fps)")
    return parser.parse_args()


def _resolve_task_defaults(args: argparse.Namespace) -> None:
    """Fill in data-root / save-dir / dataset-name from train_config when unset.

    Only resolves the cano / ae-10imu defaults here; ae-amass and ae-all resolve
    their own AMASS paths inside `main()` so the per-source config stays explicit.
    """
    if args.task == "cano":
        if args.data_root is None:
            args.data_root = train_config.PROCESS_DATA_ROOT
        if args.save_dir is None:
            args.save_dir = train_config.PROCESS_CACHE_SAVE_DIR
        if args.dataset_name is None:
            args.dataset_name = train_config.PROCESS_DATASET_NAME
    elif args.task == "ae-10imu":
        if args.data_root is None:
            args.data_root = train_config.AE_10IMU_DATA_ROOT
        if args.save_dir is None:
            args.save_dir = train_config.AE_10IMU_SAVE_DIR
        if args.dataset_name is None:
            args.dataset_name = train_config.AE_10IMU_DATASET_NAME


def main() -> None:
    args = parse_args()
    _resolve_task_defaults(args)

    if args.task == "cano":
        process_data(
            data_root=args.data_root,
            save_dir=args.save_dir,
            dataset_name=args.dataset_name,
            acc_scale=args.acc_scale,
            fps=args.fps,
            data_type=args.data_type,
        )
    elif args.task == "ae-10imu":
        process_ae_10imu(
            data_root=args.data_root,
            save_dir=args.save_dir,
            dataset_name=args.dataset_name,
            acc_scale=args.acc_scale,
            data_type=args.data_type,
            keep_ratio=args.keep_ratio,
        )
    elif args.task == "ae-amass":
        process_ae_amass(
            data_root=train_config.AE_AMASS_DATA_ROOT if args.data_root is None else args.data_root,
            save_dir=train_config.AE_AMASS_SAVE_DIR if args.save_dir is None else args.save_dir,
            dataset_name=train_config.AE_AMASS_DATASET_NAME if args.dataset_name is None else args.dataset_name,
            acc_scale=args.acc_scale,
            downsample_step=args.amass_downsample_step,
            keep_ratio=args.keep_ratio,
        )
    elif args.task == "ae-all":
        process_ae_10imu(
            data_root=train_config.AE_10IMU_DATA_ROOT,
            save_dir=train_config.AE_10IMU_SAVE_DIR,
            dataset_name=train_config.AE_10IMU_DATASET_NAME,
            acc_scale=args.acc_scale,
            data_type=args.data_type,
            keep_ratio=args.keep_ratio,
        )
        process_ae_amass(
            data_root=train_config.AE_AMASS_DATA_ROOT,
            save_dir=train_config.AE_AMASS_SAVE_DIR,
            dataset_name=train_config.AE_AMASS_DATASET_NAME,
            acc_scale=args.acc_scale,
            downsample_step=args.amass_downsample_step,
            keep_ratio=args.keep_ratio,
        )


if __name__ == "__main__":
    main()
