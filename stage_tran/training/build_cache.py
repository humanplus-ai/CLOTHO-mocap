"""Build V3 training sequences from aligned per-clip Stage Tran data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from stage_tran import config
from stage_tran.features import build_tran_features, contact_motion_features
from stage_tran.smpl import FootGeometry, forward_kinematics
from stage_tran.trajectory import backward_velocity
from stage_tran.so3 import axis_angle_to_matrix
from ._common import file_hash, write_json


def _person_id(folder: Path):
    excluded = {
        "train", "jump", "walk", "run", "long", "sit", "lay", "golf",
        "ride", "bag", "pick", "call", "warm", "step", "bow", "tie",
    }
    for name in (folder.name, folder.parent.name):
        for token in re.split(r"[_\W]+", name.lower()):
            if re.fullmatch(r"[a-z]{2,4}", token) and token not in excluded:
                return token
    return None


def _rotation(path: Path):
    value = torch.load(path, map_location="cpu", weights_only=False).float()
    if value.ndim == 3 and value.shape[-1] == 3:
        value = axis_angle_to_matrix(value.reshape(-1, 3)).reshape(-1, 24, 3, 3)
    if value.ndim != 4 or value.shape[1:] != (24, 3, 3):
        raise ValueError(f"Expected [T,24,3,3] or [T,24,3] rotations in {path}")
    return value


def _acceleration(path: Path):
    value = torch.load(path, map_location="cpu", weights_only=False).float()
    if value.ndim == 4 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"Expected acceleration [T,N,3] in {path}, got {tuple(value.shape)}")
    if value.shape[1] == 11:
        value = torch.cat((value[:, :5], value[:, 6:]), dim=1)
    if value.shape[1] != config.IMU_NUM:
        raise ValueError(f"Expected 10 IMUs in {path}, got {value.shape[1]}")
    return value.clamp(-60, 60)


def _finite_difference(position, fps):
    if len(position) < 3:
        return torch.zeros_like(position)
    middle = position[2:] - position[:-2]
    first = -3 * position[0] + 4 * position[1] - position[2]
    last = 3 * position[-1] - 4 * position[-2] + position[-3]
    return torch.cat((first[None], middle, last[None]), dim=0) * (fps / 2)


def _contact_supervision(points, fps):
    speed = _finite_difference(points, fps).norm(dim=-1)
    contact = torch.full_like(speed, 0.5)
    contact[0] = 0
    contact[speed < 0.24] = 1
    contact[speed > 0.36] = 0
    while bool((contact == 0.5).any()):
        contact[contact == 0.5] = contact[:-1][(contact == 0.5)[1:]]
    ambiguous = (speed >= 0.24) & (speed <= 0.36)
    changed = torch.zeros_like(contact, dtype=torch.bool)
    changed[1:] = contact[1:] != contact[:-1]
    changed = F.max_pool1d(changed.T.float()[None], 5, stride=1, padding=2)[0].T.bool()
    weight = torch.ones_like(contact)
    weight[ambiguous | changed] = 0.2
    return contact, weight


def _load_sequence(folder, *, pose_name, acc_name, fps, smpl):
    pose_path, acc_path = folder / pose_name, folder / acc_name
    pose = _rotation(pose_path)
    gt_pose = _rotation(folder / "pose.pt")
    acc = _acceleration(acc_path)
    position = torch.load(folder / "tran.pt", map_location="cpu", weights_only=False).float()
    gt_joints = torch.load(folder / "joint.pt", map_location="cpu", weights_only=False).float()
    n = min(len(pose), len(gt_pose), len(acc), len(position), len(gt_joints))
    pose, gt_pose, acc, position, gt_joints = [v[:n] for v in (pose, gt_pose, acc, position, gt_joints)]
    if n < config.WINDOW_LEN:
        raise ValueError(f"Sequence shorter than {config.WINDOW_LEN} frames: {folder}")
    global_rotation, joints = forward_kinematics(pose, smpl.offsets)
    rotation = global_rotation[:, 0]
    feet = joints[:, list(config.J_CONTACT)] - joints[:, :1]
    features = build_tran_features(
        R_global=global_rotation, joints=joints, acc_world=acc
    )
    motion = contact_motion_features(rotation, feet, fps=fps)
    velocity = _finite_difference(position, fps)
    vertical = velocity[:, 1:2]
    horizontal = velocity.clone()
    horizontal[:, 1] = 0
    horizontal_root = torch.matmul(rotation.transpose(-1, -2), horizontal[..., None]).squeeze(-1)
    contact, confidence = _contact_supervision(gt_joints[:, list(config.J_CONTACT)], fps)
    y = torch.cat((vertical, horizontal_root, contact), dim=-1)
    return {
        "name": folder.name,
        "source": str(folder.resolve()),
        "person": _person_id(folder),
        "fps": float(fps),
        "x": features.half(),
        "motion_features": motion.half(),
        "y": y.float(),
        "root_rotation": rotation.half(),
        "feet": feet.float(),
        "position": position.float(),
        "gt_velocity": velocity.float(),
        "foot_velocity": backward_velocity(feet, fps=fps).float(),
        "contact_weight": confidence.float(),
        "gt_foot_speed": _finite_difference(gt_joints[:, list(config.J_CONTACT)], fps).norm(dim=-1),
        "pose": pose.half(),
        "gt_pose": gt_pose.half(),
        "acc_world": acc.half(),
    }, {"pose": file_hash(pose_path), "acc": file_hash(acc_path),
        "ground_truth_pose": file_hash(folder / "pose.pt"),
        "translation": file_hash(folder / "tran.pt"),
        "joints": file_hash(folder / "joint.pt")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON with train and validation arrays of clip directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smpl-model", type=Path, default=Path("models/SMPL_male.pkl"))
    parser.add_argument("--pose-name", default="pose_base_lip.pt")
    parser.add_argument("--acc-name", default="acc_denoised_10_U100hL7.07h_residual.pt")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.fps != 30.0:
        raise ValueError("online_guarded training data must be aligned at 30 Hz")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = {key: [Path(item).resolve() for item in manifest.get(key, [])]
              for key in ("train", "validation")}
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Manifest requires nonempty train and validation splits")
    train_paths = {str(p) for p in splits["train"]}
    val_paths = {str(p) for p in splits["validation"]}
    if train_paths & val_paths:
        raise ValueError("Train and validation directories overlap")
    train_names = {p.name for p in splits["train"]}
    if train_names & {p.name for p in splits["validation"]}:
        raise ValueError("Train and validation clip names overlap")
    if any("greenoutfit" in str(p).lower() for paths in splits.values() for p in paths):
        raise ValueError("GreenOutfit is reserved for final evaluation, not cache fitting")
    people = {
        key: {_person_id(p) for p in paths if _person_id(p) is not None}
        for key, paths in splits.items()
    }
    if people["train"] & people["validation"]:
        raise ValueError("Train and validation people overlap")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    smpl = FootGeometry(args.smpl_model, args.device)
    payload, sources = {}, {}
    for split, folders in splits.items():
        payload[split], sources[split] = [], []
        for index, folder in enumerate(folders, 1):
            missing = [name for name in (args.pose_name, args.acc_name, "pose.pt", "tran.pt", "joint.pt")
                       if not (folder / name).is_file()]
            if missing:
                raise FileNotFoundError(f"{folder}: missing {', '.join(missing)}")
            sequence, hashes = _load_sequence(
                folder, pose_name=args.pose_name, acc_name=args.acc_name,
                fps=args.fps, smpl=smpl,
            )
            payload[split].append(sequence)
            sources[split].append({"name": folder.name, "source": str(folder), "sha256": hashes})
            if index % 10 == 0 or index == len(folders):
                print(f"[{split}] {index}/{len(folders)}", flush=True)
    torch.save(payload, args.output)
    write_json(args.output.with_name(args.output.name + ".manifest.json"), {
        "schema": 1,
        "fps": args.fps,
        "window_len": config.WINDOW_LEN,
        "input_dim": config.INPUT_SIZE + 12,
        "pose_name": args.pose_name,
        "acc_name": args.acc_name,
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": file_hash(args.manifest),
        "sequence_cache_sha256": file_hash(args.output),
        "people": {key: sorted(value) for key, value in people.items()},
        "test_data_loaded": False,
        "sequences": sources,
    })
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
