"""
Synthesize vacc_10.pt / vrot_10.pt (and joint.pt) from pose.pt (+ tran.pt) via SMPL vertex and joint FK.

Same logic as the repository `vim_imu.py`: 10-slot SMPL vertex indices + joint indices,
`articulate.ParametricModel.forward_kinematics`, and vertex second-difference acceleration.

From repository root:
  python submission_release/synth_vacc_vrot.py --data-root submission_release/eval_data/category_01 \\
      --smpl models/SMPL_male.pkl

All category_* under eval_data:
  python submission_release/synth_vacc_vrot.py --all-categories --smpl models/SMPL_male.pkl

Dry-run (print only):
  python submission_release/synth_vacc_vrot.py --all-categories --smpl models/SMPL_male.pkl --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import articulate as art
import torch

# 10-IMU layout: SMPL joint indices and mesh vertex indices (fixed layout).
DEFAULT_JOINT_INDICES: List[int] = [18, 19, 16, 17, 12, 4, 5, 1, 2, 0]
DEFAULT_VERTEX_INDICES: Sequence[int] = (
    1961,
    5424,
    1505,
    4917,
    1305,
    3187,
    6585,
    850,
    4333,
    4298,
)


def _syn_acc(v: torch.Tensor, fps: float, smooth_n: int = 4) -> torch.Tensor:
    """Second-difference acceleration from vertex trajectories (same as legacy _syn_acc)."""
    mid = smooth_n // 2
    acc = torch.stack(
        [(v[i] + v[i + 2] - 2 * v[i + 1]) * fps * fps for i in range(0, v.shape[0] - 2)]
    )
    acc = torch.cat((torch.zeros_like(acc[:1]), acc, torch.zeros_like(acc[:1])))
    if mid != 0:
        acc[smooth_n:-smooth_n] = torch.stack(
            [
                (v[i] + v[i + smooth_n * 2] - 2 * v[i + smooth_n])
                * fps
                * fps
                / (smooth_n**2)
                for i in range(0, v.shape[0] - smooth_n * 2)
            ]
        )
    return acc


def collect_leaf_dirs(root: Path) -> List[Path]:
    """Leaf = directory with no subdirectories (same convention as eval)."""
    leaves: List[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        if not dirnames:
            leaves.append(Path(dirpath))
    leaves.sort()
    return leaves


def _resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            print("[warn] CUDA not available; using CPU.", file=sys.stderr)
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def process_leaf(
    user_path: Path,
    body_model: art.ParametricModel,
    ji_mask: Sequence[int],
    fps: float,
    chunk: int,
    device: torch.device,
    dry_run: bool,
) -> None:
    pose_path = user_path / "pose.pt"
    if not pose_path.is_file():
        print(f"[skip] missing pose.pt: {user_path}")
        return

    pose = torch.load(pose_path, map_location=device)
    tran_path = user_path / "tran.pt"
    if tran_path.is_file():
        tran = torch.load(tran_path, map_location=device)
    else:
        tran = torch.zeros(pose.shape[0], 3, device=device, dtype=pose.dtype)

    pose = art.math.axis_angle_to_rotation_matrix(pose).view(-1, 24, 3, 3).to(device)

    grot = torch.empty(0, 24, 3, 3, device=device)
    joint = torch.empty(0, 24, 3, device=device)
    n_vert = len(DEFAULT_VERTEX_INDICES)
    vert = torch.empty(0, n_vert, 3, device=device)

    for p, t in zip(pose.split(chunk), tran.split(chunk)):
        grot_, joint_, vert_ = body_model.forward_kinematics(p, None, t, calc_mesh=True)
        grot = torch.cat((grot, grot_), dim=0)
        joint = torch.cat((joint, joint_), dim=0)
        vert = torch.cat((vert, vert_), dim=0)

    vrot = grot[:, list(ji_mask)]
    vacc = _syn_acc(vert, fps=fps)

    if dry_run:
        print(f"[dry-run] would write vrot_10.pt, vacc_10.pt, joint.pt under: {user_path}")
        return

    torch.save(vrot.cpu(), user_path / "vrot_10.pt")
    torch.save(vacc.cpu(), user_path / "vacc_10.pt")
    torch.save(joint.cpu(), user_path / "joint.pt")
    print(f"{user_path}, done.")


def iter_category_roots(eval_parent: Path) -> Iterable[Path]:
    for p in sorted(eval_parent.glob("category_*")):
        if p.is_dir():
            yield p


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize vacc_10 / vrot_10 from pose + SMPL.")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Single dataset root containing leaf sequence folders.",
    )
    ap.add_argument(
        "--all-categories",
        action="store_true",
        help="Process every category_* under submission_release/eval_data (or --eval-parent).",
    )
    ap.add_argument(
        "--eval-parent",
        type=Path,
        default=None,
        help="Parent of category_* folders; default: eval_data next to this script.",
    )
    ap.add_argument("--smpl", type=Path, required=True, help="Path to SMPL_male.pkl")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--chunk", type=int, default=800, help="FK chunk size (frames) to cap memory.")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not args.smpl.is_file():
        print(f"[error] SMPL file not found: {args.smpl}", file=sys.stderr)
        return 1

    eval_parent = args.eval_parent
    if eval_parent is None:
        eval_parent = Path(__file__).resolve().parent / "eval_data"

    roots: List[Path] = []
    if args.all_categories:
        roots.extend(iter_category_roots(eval_parent))
        if not roots:
            print(f"[error] no category_* under: {eval_parent}", file=sys.stderr)
            return 1
    elif args.data_root is not None:
        roots.append(args.data_root)
    else:
        ap.error("Specify --data-root or --all-categories")

    device = _resolve_device(args.device)
    vi = torch.tensor(list(DEFAULT_VERTEX_INDICES), dtype=torch.long, device=device)
    body_model = art.ParametricModel(str(args.smpl), vert_mask=vi, device=device)

    for root in roots:
        if not root.is_dir():
            print(f"[skip] not a directory: {root}")
            continue
        print(f"\n=== root: {root} ===")
        leaves = collect_leaf_dirs(root)
        print(f"leaf count: {len(leaves)}")
        for leaf in leaves:
            process_leaf(
                leaf,
                body_model,
                DEFAULT_JOINT_INDICES,
                args.fps,
                args.chunk,
                device,
                args.dry_run,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
