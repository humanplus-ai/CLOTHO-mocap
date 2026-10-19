"""Stage Tran 输入特征：RRJ / pRJ + 根系 IMU 加速度。"""
from __future__ import annotations

import math

import torch

from stage_tran.so3 import axis_angle_to_matrix, forward_kinematics_R
from stage_tran import config

MOTION_FEATURE_DIM = 12


def contact_motion_features(
    root_rotation: torch.Tensor,
    relative_feet: torch.Tensor,
    *,
    fps: float = config.FPS,
) -> torch.Tensor:
    """Root-frame gravity, angular velocity and world foot motion; strictly causal."""
    from stage_tran.so3 import matrix_to_axis_angle
    from stage_tran.trajectory import backward_velocity

    gravity = -root_rotation[:, 1, :]
    foot_velocity = backward_velocity(relative_feet, fps=fps)
    foot_velocity_root = torch.einsum("tij,tkj->tki", root_rotation.transpose(-1, -2), foot_velocity)
    delta_rotation = root_rotation[:-1].transpose(-1, -2) @ root_rotation[1:]
    angular_velocity = torch.cat((root_rotation.new_zeros(1, 3), matrix_to_axis_angle(delta_rotation) * fps), dim=0)
    return torch.cat((gravity, angular_velocity, foot_velocity_root.flatten(1)), dim=-1)


def _walking_noise(shape: tuple[int, ...], std: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """累积随机游走噪声（对齐 GlobalPose ``_walking_noise``）。"""
    step = torch.normal(
        torch.zeros(shape),
        float(std),
        generator=generator,
    )
    return torch.cumsum(step, dim=0)


def root_relative_joint_rotations(
    R_global: torch.Tensor,
    *,
    reduce_joints: tuple[int, ...] = config.J_REDUCE,
) -> torch.Tensor:
    """
    根系下的相对关节旋转 ``RRJ``。

    Args:
        R_global: ``[T, 24, 3, 3]``
        reduce_joints: 参与特征的关节下标
    Returns:
        ``[T, |J|, 3, 3]``，``R_root^T @ R_j``
    """
    R_root = R_global[:, 0]
    R_sel = R_global[:, list(reduce_joints)]
    return torch.matmul(R_root.transpose(-1, -2).unsqueeze(1), R_sel)


def root_relative_joint_positions(
    joints: torch.Tensor,
    R_root: torch.Tensor,
) -> torch.Tensor:
    """
    根系下、相对骨盆的关节位置 ``pRJ``（除根外 23 关节）。

    Args:
        joints: ``[T, 24, 3]``（可用无平移的 ``joint_base_lip``）
        R_root: ``[T, 3, 3]``
    Returns:
        ``[T, 23, 3]``
    """
    rel = joints[:, 1:] - joints[:, :1]
    return torch.matmul(rel, R_root)


def world_acc_to_root_frame(acc_world: torch.Tensor, R_root: torch.Tensor) -> torch.Tensor:
    """
    将 SMPL 世界系 10 路 IMU 加速度转到根系。

    ``a_root = R_root^T @ a_world``（逐传感器）。

    Args:
        acc_world: ``[T, N, 3]``，N=10
        R_root: ``[T, 3, 3]`` base 全局根旋转
    Returns:
        ``[T, N, 3]``
    """
    acc_world = acc_world.float()
    R_root = R_root.float()
    if acc_world.ndim != 3 or acc_world.shape[-1] != 3:
        raise ValueError(f"acc_world 应为 [T,N,3]，实际 {tuple(acc_world.shape)}")
    if R_root.ndim != 3 or R_root.shape[-2:] != (3, 3):
        raise ValueError(f"R_root 应为 [T,3,3]，实际 {tuple(R_root.shape)}")
    if acc_world.shape[0] != R_root.shape[0]:
        raise ValueError(
            f"acc_world 与 R_root 长度不一致: {acc_world.shape[0]} vs {R_root.shape[0]}"
        )
    return torch.einsum("tij,tbj->tbi", R_root.transpose(-1, -2), acc_world)


def acc_frame_delta(acc_root: torch.Tensor) -> torch.Tensor:
    """
    加速度帧间差分；首帧填零。

    Args:
        acc_root: ``[T, N, 3]``
    Returns:
        ``[T, N, 3]``
    """
    out = torch.zeros_like(acc_root)
    if acc_root.shape[0] > 1:
        out[1:] = acc_root[1:] - acc_root[:-1]
    return out


def flatten_pose_features(rrj: torch.Tensor, prj: torch.Tensor) -> torch.Tensor:
    """将 ``RRJ`` / ``pRJ`` 拼成 ``[T, POSE_FEATURE_DIM]``。"""
    return torch.cat((rrj.reshape(rrj.shape[0], -1), prj.reshape(prj.shape[0], -1)), dim=-1)


def flatten_tran_features(
    rrj: torch.Tensor,
    prj: torch.Tensor,
    acc_root: torch.Tensor,
    acc_delta: torch.Tensor,
) -> torch.Tensor:
    """将姿态 + 根系 IMU 特征拼成 ``[T, INPUT_SIZE]``。"""
    return torch.cat(
        (
            flatten_pose_features(rrj, prj),
            acc_root.reshape(acc_root.shape[0], -1),
            acc_delta.reshape(acc_delta.shape[0], -1),
        ),
        dim=-1,
    )


def build_pose_features(
    R_local: torch.Tensor | None = None,
    *,
    R_global: torch.Tensor | None = None,
    joints: torch.Tensor,
    reduce_joints: tuple[int, ...] = config.J_REDUCE,
) -> torch.Tensor:
    """
    由局部或全局姿态 + 关节位置构建仅姿态特征（204 维，兼容旧 checkpoint）。

    Args:
        R_local: ``[T, 24, 3, 3]``；若已给 ``R_global`` 可省略
        R_global: ``[T, 24, 3, 3]`` 预计算全局旋转
        joints: ``[T, 24, 3]`` base 关节（通常 ``joint_base_lip``）
    Returns:
        ``[T, POSE_FEATURE_DIM]``
    """
    if R_global is None:
        if R_local is None:
            raise ValueError("build_pose_features requires R_local or R_global")
        R_global = forward_kinematics_R(R_local)
    rrj = root_relative_joint_rotations(R_global, reduce_joints=reduce_joints)
    prj = root_relative_joint_positions(joints.float(), R_global[:, 0].float())
    return flatten_pose_features(rrj, prj)


def build_tran_features(
    R_local: torch.Tensor | None = None,
    *,
    R_global: torch.Tensor | None = None,
    joints: torch.Tensor,
    acc_world: torch.Tensor,
    reduce_joints: tuple[int, ...] = config.J_REDUCE,
) -> torch.Tensor:
    """
    构建姿态 + 根系 IMU 加速度特征。

    Args:
        R_local: ``[T, 24, 3, 3]``；若已给 ``R_global`` 可省略
        R_global: ``[T, 24, 3, 3]`` 预计算全局旋转（LIP base）
        joints: ``[T, 24, 3]`` base 关节
        acc_world: ``[T, 10, 3]`` SMPL 世界系去重力加速度
    Returns:
        ``[T, INPUT_SIZE]``
    """
    if R_global is None:
        if R_local is None:
            raise ValueError("build_tran_features requires R_local or R_global")
        R_global = forward_kinematics_R(R_local)
    R_root = R_global[:, 0].float()
    rrj = root_relative_joint_rotations(R_global, reduce_joints=reduce_joints)
    prj = root_relative_joint_positions(joints.float(), R_root)
    acc_root = world_acc_to_root_frame(acc_world, R_root)
    acc_delta = acc_frame_delta(acc_root)
    return flatten_tran_features(rrj, prj, acc_root, acc_delta)


def augment_pose_features(
    features: torch.Tensor,
    *,
    rrj_walk_std: float = config.FEATURE_NOISE_RRJ_WALK_STD,
    rrj_bias_std: float = config.FEATURE_NOISE_RRJ_BIAS_STD,
    prj_std: float = config.FEATURE_NOISE_PRJ_STD,
    acc_std: float = config.FEATURE_NOISE_ACC_STD,
    acc_delta_std: float = config.FEATURE_NOISE_ACC_DELTA_STD,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    对窗口特征施加轻度噪声（对齐 GlobalPose 训练增强量级）。

    前 ``|J|*9`` 维按旋转扰动近似；``pRJ`` / ``acc_root`` / ``acc_delta`` 加高斯噪声。
    """
    t = features.shape[0]
    n_rrj = len(config.J_REDUCE) * 9
    n_pose = config.POSE_FEATURE_DIM
    out = features.clone()
    rrj = out[:, :n_rrj].reshape(t, len(config.J_REDUCE), 3, 3)
    noise_aa = _walking_noise((t, len(config.J_REDUCE), 3), rrj_walk_std, generator)
    noise_aa = noise_aa + torch.randn(
        len(config.J_REDUCE), 3, generator=generator
    ) * rrj_bias_std
    dR = axis_angle_to_matrix(noise_aa.reshape(-1, 3)).reshape_as(rrj)
    rrj = torch.matmul(rrj, dR.to(dtype=rrj.dtype))
    out[:, :n_rrj] = rrj.reshape(t, -1)
    k = math.sqrt(math.pi / 8.0)
    out[:, n_rrj:n_pose] = out[:, n_rrj:n_pose] + torch.randn(
        t, 23 * 3, generator=generator, dtype=out.dtype
    ) * (prj_std * k)
    if out.shape[-1] > n_pose:
        out[:, config.ACC_SLICE] = out[:, config.ACC_SLICE] + torch.randn(
            t, config.ACC_FEATURE_DIM, generator=generator, dtype=out.dtype
        ) * acc_std
        out[:, config.ACC_DELTA_SLICE] = out[:, config.ACC_DELTA_SLICE] + torch.randn(
            t, config.ACC_DELTA_FEATURE_DIM, generator=generator, dtype=out.dtype
        ) * acc_delta_std
    return out
