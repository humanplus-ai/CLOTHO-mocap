"""Train lower-body pose geometry and fit the flat-floor height offset."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from stage_tran import config
from stage_tran.flat_plane_observer import FlatPlaneSettings, replay_flat_plane
from stage_tran.foot_geometry import FootGeometryCalibration, LEG_JOINTS, load_geometry
from stage_tran.load import load_model
from stage_tran.online_guarded import ROOT as DEPLOYMENT_ROOT
from stage_tran.smpl import FootGeometry
from stage_tran.so3 import axis_angle_to_matrix
from stage_tran.stream import V3Stream
from ._common import file_hash, validate_splits, write_json


def _pose_matrices(value):
    value = value.float()
    if value.ndim == 3 and value.shape[-1] == 3:
        value = axis_angle_to_matrix(value.reshape(-1, 3)).reshape(-1, 24, 3, 3)
    if value.ndim != 4 or value.shape[1:] != (24, 3, 3):
        raise ValueError(f"Expected [T,24,3,3] rotations, got {tuple(value.shape)}")
    return value


@torch.inference_mode()
def _geometry_arrays(pose, smpl, net=None, chunk=256):
    joints_all, soles_all, angles_all = [], [], []
    for block in pose.split(chunk):
        block = block.to(smpl.joints.device)
        fixed, angle = (block, block.new_zeros(len(block), 8, 3)) if net is None else net(block)
        joints, soles = smpl(fixed)
        joints_all.append(joints.cpu())
        soles_all.append(soles.cpu())
        angles_all.append(angle.cpu())
    return torch.cat(joints_all), torch.cat(soles_all), torch.cat(angles_all)


def _prepare_samples(sequences, smpl, samples_per_clip):
    output = {}
    for split in ("train", "validation"):
        output[split] = []
        for sequence in sequences[split]:
            pose = _pose_matrices(sequence["pose"])
            gt_pose = _pose_matrices(sequence["gt_pose"])
            position = sequence["position"].float()
            n = min(len(pose), len(gt_pose), len(position))
            if n <= config.WINDOW_LEN - 1:
                continue
            count = min(samples_per_clip, n - (config.WINDOW_LEN - 1))
            indexes = torch.linspace(config.WINDOW_LEN - 1, n - 1, count).round().long().unique()
            gt_joints, gt_soles, _ = _geometry_arrays(gt_pose[indexes], smpl)
            gt_low = gt_soles[..., 1].amin(dim=2)
            world_low = gt_low.amin(dim=1) + (position[indexes, 1] - position[config.WINDOW_LEN - 1, 1])
            floor = float(world_low.median())
            iqr = float(torch.quantile(world_low, 0.75) - torch.quantile(world_low, 0.25))
            output[split].append({
                "name": sequence["name"],
                "source": sequence["source"],
                "pose": pose[indexes],
                "gt_joints": gt_joints,
                "gt_low": gt_low,
                "gt_sampled_plane_y_m": floor,
                "gt_low_envelope_iqr_m": iqr,
                "plane_fit_eligible": iqr <= 0.04 and float((world_low - floor).abs().le(0.02).float().mean()) >= 0.5,
            })
    if not output["train"] or not output["validation"]:
        raise ValueError("No usable geometry samples in train or validation split")
    return output


@torch.inference_mode()
def _score_geometry(net, records, smpl):
    rows = []
    for record in records:
        joints, soles, angle = _geometry_arrays(record["pose"], smpl, net)
        joint_error = joints[:, LEG_JOINTS] - record["gt_joints"][:, LEG_JOINTS]
        low_error = soles[..., 1].amin(dim=2) - record["gt_low"]
        row = {
            "lower_mpjpe_m": float(joint_error.norm(dim=-1).mean()),
            "sole_low_y_rmse_m": float(low_error.square().mean().sqrt()),
            "rotation_mean_deg": float(angle.norm(dim=-1).mean().rad2deg()),
        }
        row["selection_loss"] = row["lower_mpjpe_m"] / 0.05 + row["sole_low_y_rmse_m"] / 0.03
        rows.append({"name": record["name"], **row})
    keys = rows[0].keys() - {"name"}
    return {"mean": {key: float(np.mean([row[key] for row in rows])) for key in keys}, "per_clip": rows}


def _train_geometry(samples, args, smpl):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    records = samples["train"]
    train_pose = torch.cat([record["pose"] for record in records]).to(args.device)
    train_joints = torch.cat([record["gt_joints"] for record in records]).to(args.device)
    train_low = torch.cat([record["gt_low"] for record in records]).to(args.device)
    lengths = [len(record["pose"]) for record in records]
    starts = torch.tensor(np.r_[0, np.cumsum(lengths)[:-1]], device=args.device)
    sizes = torch.tensor(lengths, device=args.device)
    best_score, selected = float("inf"), None
    for kind, epochs in (("identity", 0), ("constant", 4), ("pose", args.epochs)):
        net = FootGeometryCalibration(kind=kind).to(args.device)
        optimizer = (torch.optim.AdamW(net.parameters(), lr=0.003 if kind == "constant" else 0.001,
                                       weight_decay=0.0001) if kind != "identity" else None)
        history, kind_best = [], float("inf")
        for epoch in range(epochs + 1):
            started = time.monotonic()
            losses = []
            if epoch:
                net.train()
                for _ in range(args.steps_per_epoch):
                    clip = torch.randint(len(lengths), (args.batch_size,), device=args.device)
                    indexes = starts[clip] + (torch.rand(args.batch_size, device=args.device) * sizes[clip]).long()
                    fixed, angle = net(train_pose[indexes])
                    joints, soles = smpl(fixed)
                    joint_error = (joints[:, LEG_JOINTS] - train_joints[indexes][:, LEG_JOINTS]) / 0.05
                    low_error = (soles[..., 1].amin(dim=2) - train_low[indexes]) / 0.03
                    loss = F.smooth_l1_loss(joint_error, torch.zeros_like(joint_error))
                    loss = loss + F.smooth_l1_loss(low_error, torch.zeros_like(low_error))
                    loss = loss + 0.01 * (angle / np.deg2rad(5)).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(float(loss.detach()))
            net.eval()
            score = _score_geometry(net, samples["validation"], smpl)
            validation_loss = score["mean"]["selection_loss"]
            row = {
                "epoch": epoch,
                "validation": score["mean"],
                "training_loss": float(np.mean(losses)) if losses else None,
                "seconds": time.monotonic() - started,
            }
            history.append(row)
            state = {
                "config": {"kind": kind, "cap_degrees": 5.0, "hidden": 64},
                "epoch": epoch,
                "model": {key: value.detach().cpu().clone() for key, value in net.state_dict().items()},
                "validation": score,
                "test_used": False,
            }
            if validation_loss < kind_best:
                kind_best = validation_loss
                torch.save(state, args.output_dir / f"geometry_{kind}.pth")
            if validation_loss < best_score:
                best_score = validation_loss
                selected = {
                    "kind": kind,
                    "epoch": epoch,
                    "validation": score["mean"],
                    "criterion": "equal-clip lower MPJPE / 0.05 + sole-low Y RMSE / 0.03",
                    "test_used": False,
                }
                torch.save(state, args.output_dir / "geometry_selected.pth")
            print(f"[geometry] {kind} epoch={epoch} selection={validation_loss:.5f}", flush=True)
            write_json(args.output_dir / f"geometry_{kind}_history.json", history)
    write_json(args.output_dir / "geometry_selection.json", selected)


@torch.inference_mode()
def _fit_plane_offset(sequences, geometry, root_checkpoint, smpl, args):
    model = load_model(root_checkpoint, args.device)
    if model.inference_config.get("anchors", {}).get("enabled", False):
        raise ValueError("The real-time floor calibration cannot use offline position anchors")
    current = json.loads((DEPLOYMENT_ROOT / "CURRENT.json").read_text(encoding="utf-8"))
    base_settings = FlatPlaneSettings(**current["observer_settings"])
    settings = replace(base_settings, plane_offset_m=0.0)
    rows = []
    for index, sequence in enumerate(sequences["train"], 1):
        pose = _pose_matrices(sequence["pose"])
        acc = sequence["acc_world"].float()
        n = min(len(pose), len(acc))
        if n <= config.WINDOW_LEN - 1:
            continue
        stream = V3Stream(model, smpl.offsets, fps=config.FPS, window_len=config.WINDOW_LEN)
        roots, probabilities = [], []
        for frame in range(n):
            result = stream.update(pose[frame], acc[frame])
            if frame >= config.WINDOW_LEN - 1:
                roots.append(result["translation_v3"].numpy())
                probabilities.append(result["contact_prob"].numpy())
        scored_pose = pose[config.WINDOW_LEN - 1:n]
        fixed, _ = geometry(scored_pose.to(args.device))
        _, soles = smpl(fixed)
        truth = sequence["position"][config.WINDOW_LEN - 1:n].float()
        gt_pose = _pose_matrices(sequence["gt_pose"])[config.WINDOW_LEN - 1:n]
        _, gt_soles = smpl(gt_pose.to(args.device))
        gt_low = gt_soles[..., 1].amin(dim=2).cpu().numpy()
        world_low = gt_low.min(axis=1) + (truth[:, 1].numpy() - float(truth[0, 1]))
        floor = float(np.median(world_low))
        spread = float(np.quantile(world_low, 0.75) - np.quantile(world_low, 0.25))
        eligible = spread <= 0.04 and float(np.mean(np.abs(world_low - floor) <= 0.02)) >= 0.5
        if not eligible:
            continue
        _, trace = replay_flat_plane(
            np.asarray(roots), soles.cpu().numpy(), np.asarray(probabilities),
            fps=config.FPS, settings=settings,
        )
        predicted = trace[-1]["plane_y_m"]
        if predicted is None:
            continue
        rows.append({
            "name": sequence["name"],
            "ground_truth_plane_y_m": floor,
            "predicted_plane_y_m": float(predicted),
            "target_offset_m": floor - float(predicted),
            "ready_frame": trace[-1]["ready_frame"],
        })
        if index % 10 == 0:
            print(f"[height] processed {index}/{len(sequences['train'])} training clips", flush=True)
    if len(rows) < 10:
        return {
            "status": "insufficient_training_clips",
            "plane_offset_m": None,
            "usable_clips": len(rows),
            "minimum_required": 10,
            "rows": rows,
            "test_used": False,
        }
    values = np.asarray([row["target_offset_m"] for row in rows])
    return {
        "status": "calibrated",
        "plane_offset_m": float(np.clip(np.median(values), -0.1, 0.1)),
        "usable_clips": len(rows),
        "target_offset_iqr_m": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
        "source_split": "train",
        "observer_settings": {**current["observer_settings"], "plane_offset_m": 0.0},
        "rows": rows,
        "test_used": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-cache", type=Path, required=True)
    parser.add_argument("--root-checkpoint", type=Path, required=True,
                        help="V3 root checkpoint used for the floor-height calibration")
    parser.add_argument("--smpl-model", type=Path, default=Path("models/SMPL_male.pkl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-clip", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.resolve() == (DEPLOYMENT_ROOT / "weights").resolve():
        raise ValueError("Training output must not point at the deployed weights directory")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new output directory for each training run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.sequence_cache, map_location="cpu", weights_only=False)
    validate_splits(data)
    smpl = FootGeometry(args.smpl_model, args.device)
    samples = _prepare_samples(data, smpl, args.samples_per_clip)
    torch.save(samples, args.output_dir / "geometry_samples.pt")
    write_json(args.output_dir / "sample_manifest.json", {
        "sequence_cache_sha256": file_hash(args.sequence_cache),
        "smpl_model_sha256": file_hash(args.smpl_model),
        "train_clips": len(samples["train"]),
        "validation_clips": len(samples["validation"]),
        "plane_fit_eligible_train_clips": sum(row["plane_fit_eligible"] for row in samples["train"]),
        "test_used": False,
    })
    _train_geometry(samples, args, smpl)
    geometry, _ = load_geometry(args.output_dir / "geometry_selected.pth", args.device)
    calibration = _fit_plane_offset(data, geometry, args.root_checkpoint, smpl, args)
    calibration["root_checkpoint_sha256"] = file_hash(args.root_checkpoint)
    calibration["geometry_checkpoint_sha256"] = file_hash(args.output_dir / "geometry_selected.pth")
    calibration["sequence_cache_sha256"] = file_hash(args.sequence_cache)
    write_json(args.output_dir / "height_calibration.json", calibration)
    print(f"[height] {calibration['status']}: {calibration['plane_offset_m']}", flush=True)


if __name__ == "__main__":
    main()
