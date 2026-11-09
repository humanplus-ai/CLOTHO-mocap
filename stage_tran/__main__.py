"""Replay aligned pose/IMU tensors without hardware or Unity."""

import argparse
from pathlib import Path

import torch

from .online_guarded import OnlineGuarded


def _tensor(path):
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Expected a tensor in {path}")
    return value.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", type=Path, required=True, help="Local rotations [T,24,3,3]")
    parser.add_argument("--acc", type=Path, required=True, help="World acceleration [T,10,3], m/s^2, gravity removed")
    parser.add_argument("--rot", type=Path, required=True, help="IMU orientation [T,10,3,3]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smpl", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tran-profile", choices=("current", "fivepoint"), default="current")
    parser.add_argument("--assume-flat-floor", action="store_true", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output path: {args.output}")
    pose, acc, rotation = map(_tensor, (args.pose, args.acc, args.rot))
    if not (len(pose) == len(acc) == len(rotation)) or len(pose) == 0:
        raise ValueError("Pose and IMU tensors must have equal nonzero frame counts at 30 Hz")
    if pose.shape[1:] != (24, 3, 3) or acc.shape[1:] != (10, 3) or rotation.shape[1:] != (10, 3, 3):
        raise ValueError("Expected pose [T,24,3,3], acceleration [T,10,3], rotations [T,10,3,3]")
    tracker = OnlineGuarded(args.smpl, assume_flat_floor=args.assume_flat_floor,
                            device=args.device, profile=args.tran_profile)
    rows, diagnostics = [], []
    for index in range(len(pose)):
        result = tracker.update(pose[index], acc_world=acc[index], imu_rotation=rotation[index])
        rows.append(result)
        diagnostics.append(result["diagnostics"])
        if (index + 1) % 300 == 0:
            print(f"[online_guarded] {index + 1}/{len(pose)} {diagnostics[-1]['status']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "method": "online_guarded", "fps": tracker.config["fps"], "config": tracker.config,
        "tran_profile": args.tran_profile,
        "scoring_start": tracker.config["warmup_frames"],
        "ready": torch.tensor([r["ready"] for r in rows]),
        "invalid_imu_held": torch.tensor([r["invalid_imu_held"] for r in rows]),
        **{key: torch.stack([r[key] for r in rows]) for key in
           ("pose", "joints", "translation", "translation_v3", "v_world", "contact_prob",
            "stationary_prob", "foot_contact_prob")},
        "stationary_joints": tuple(rows[0]["stationary_joints"]),
        "diagnostics": diagnostics,
    }, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
