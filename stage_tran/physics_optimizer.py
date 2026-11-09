"""Prediction-only contact/inverse-dynamics QP inspired by GlobalPose.

MuJoCo supplies the articulated mass matrix, bias forces and Jacobians. The
optimization follows GlobalPose's pose/position PD tracking and friction-cone
contact forces, with an explicit horizontal stance anchor to suppress skating.
This is an adaptation, not the original carticulate implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation
import torch

from .smpl import FootGeometry, _SmplUnpickler, _array
from .so3 import SMPL_PARENTS


@dataclass(frozen=True)
class PhysicsSettings:
    fps: float = 30.0
    substeps: int = 2
    friction: float = 0.7
    body_mass_kg: float = 75.0
    contact_height_m: float = 0.04
    enter_speed_m_s: float = 0.40
    leave_speed_m_s: float = 0.80
    vertical_speed_m_s: float = 0.35
    confirm_frames: int = 2
    release_frames: int = 2
    max_anchor_distance_m: float = 0.20
    contact_weight: float = 40.0
    root_weight: float = 40.0
    pose_weight: float = 1.0
    residual_force_weight: float = 1e-4
    torque_weight: float = 1e-7
    force_weight: float = 1e-6
    max_acceleration: float = 1500.0
    correction_smoothing: float = 0.5
    max_correction_step_deg: float = 2.0
    max_root_correction_step_m: float = 0.01


def _numbers(value):
    return " ".join(f"{number:.12g}" for number in np.asarray(value).ravel())


def make_model(path, settings):
    """Area-weighted SMPL surface mass approximation, fixed before evaluation."""
    with Path(path).open("rb") as source:
        asset = _SmplUnpickler(source, encoding="latin1").load()
    vertices = _array(asset["v_template"])
    joints = _array(asset["J_regressor"] @ vertices)
    weights = _array(asset["weights"])
    faces = np.asarray(asset["f"], dtype=int)
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    vertex_area = np.zeros(len(vertices))
    for corner in range(3):
        np.add.at(vertex_area, faces[:, corner], area / 3)
    vertex_mass = vertex_area * settings.body_mass_kg / vertex_area.sum()
    root = ET.Element("mujoco", model="smpl_contact_qp")
    ET.SubElement(root, "compiler", angle="radian", balanceinertia="true")
    ET.SubElement(root, "option", gravity="0 -9.81 0", timestep=str(1 / settings.fps / settings.substeps))
    world = ET.SubElement(root, "worldbody")
    bodies = []
    for joint, parent in enumerate(SMPL_PARENTS):
        offset = np.zeros(3) if parent < 0 else joints[joint] - joints[parent]
        body = ET.SubElement(world if parent < 0 else bodies[parent], "body", name=f"body_{joint}", pos=_numbers(offset))
        bodies.append(body)
        if parent < 0:
            ET.SubElement(body, "freejoint", name=f"joint_{joint}")
        else:
            ET.SubElement(body, "joint", name=f"joint_{joint}", type="ball", limited="false")
        mass_distribution = vertex_mass * weights[:, joint]
        mass = mass_distribution.sum()
        center = (vertices * mass_distribution[:, None]).sum(0) / mass
        displacement = vertices - center
        covariance = (displacement * mass_distribution[:, None]).T @ displacement
        inertia = np.eye(3) * np.trace(covariance) - covariance + np.eye(3) * 1e-6
        ET.SubElement(body, "inertial", pos=_numbers(center - joints[joint]), mass=str(mass),
                      fullinertia=_numbers([inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                            inertia[0, 1], inertia[0, 2], inertia[1, 2]]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class GlobalPosePhysicsOptimizer:
    """One cached pose/root frame in, refined pose/root frame out; no GT input."""

    def __init__(self, smpl_path, settings=None):
        self.settings = settings or PhysicsSettings()
        self.smpl_sha256 = hashlib.sha256(Path(smpl_path).read_bytes()).hexdigest()
        if (self.settings.fps <= 0 or self.settings.substeps < 1
                or self.settings.friction <= 0 or self.settings.confirm_frames < 1
                or self.settings.release_frames < 1 or not 0 < self.settings.correction_smoothing <= 1
                or self.settings.max_correction_step_deg <= 0 or self.settings.max_root_correction_step_m <= 0):
            raise ValueError("Invalid physics settings")
        self.model = make_model(smpl_path, self.settings)
        self.data = mujoco.MjData(self.model)
        self.foot = FootGeometry(smpl_path)
        self.body_ids = np.array([self.model.body(f"body_{joint}").id for joint in range(24)])
        self.joint_ids = np.array([self.model.joint(f"joint_{joint}").id for joint in range(24)])
        self.qpos_addresses = self.model.jnt_qposadr[self.joint_ids]
        self.nv = self.model.nv
        self.dt = 1 / self.settings.fps / self.settings.substeps
        if self.nv != 75:
            raise ValueError(f"Expected 75 SMPL degrees of freedom, got {self.nv}")
        mu = self.settings.friction
        self.friction_basis = np.array([[mu, -mu, 0, 0], [1, 1, 1, 1], [0, 0, mu, -mu]]) / np.sqrt(1 + mu * mu)
        self.force_basis = sparse.block_diag([self.friction_basis] * 2).toarray()
        self.dimension = self.nv + 8
        self.mass_matrix = np.empty((self.nv, self.nv))
        self.jacobian = np.empty((2, 3, self.nv))
        self.jacobian_dot = np.empty_like(self.jacobian)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.previous_reference = None
        self.previous_feet = None
        self.previous_low = None
        self.plane = None
        self.active = np.zeros(2, dtype=bool)
        self.enter_count = np.zeros(2, dtype=int)
        self.leave_count = np.zeros(2, dtype=int)
        self.anchors = np.zeros((2, 3))
        self.solver = None
        self.frames = 0
        self.failures = 0
        self.last_info = None
        self.pose_correction = np.zeros((24, 3))
        self.root_correction = np.zeros(3)

    def configuration(self, pose, translation):
        # SciPy < 1.14 has no scalar_first argument; MuJoCo expects wxyz.
        quaternion = Rotation.from_matrix(np.asarray(pose, dtype=float)).as_quat()[:, [3, 0, 1, 2]]
        value = np.zeros(self.model.nq)
        value[:3] = translation
        value[3:7] = quaternion[0]
        for joint in range(1, 24):
            address = self.qpos_addresses[joint]
            value[address:address + 4] = quaternion[joint]
        return value

    def output(self):
        quaternions = np.array([self.data.qpos[3:7], *[
            self.data.qpos[address:address + 4] for address in self.qpos_addresses[1:]
        ]])
        pose = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]).as_matrix()
        return torch.tensor(pose, dtype=torch.float32), torch.tensor(self.data.qpos[:3].copy(), dtype=torch.float32)

    @torch.inference_mode()
    def _reference_geometry(self, pose, translation):
        joints, soles = self.foot.forward(torch.as_tensor(pose, dtype=torch.float32)[None])
        feet = joints[0, (10, 11)].numpy().astype(float) + translation
        low = soles[0, ..., 1].amin(dim=1).numpy().astype(float) + translation[1]
        return feet, low

    @torch.inference_mode()
    def _guarded_output(self, reference_pose, reference_root, reference_low):
        pose, root = self.output()
        relative = np.swapaxes(reference_pose, -1, -2) @ pose.numpy()
        desired = Rotation.from_matrix(relative).as_rotvec()
        change = self.settings.correction_smoothing * (desired - self.pose_correction)
        cap = np.deg2rad(self.settings.max_correction_step_deg)
        change *= np.minimum(1, cap / np.maximum(np.linalg.norm(change, axis=1, keepdims=True), 1e-12))
        self.pose_correction += change
        refined = reference_pose @ Rotation.from_rotvec(self.pose_correction).as_matrix()
        refined = torch.tensor(refined, dtype=torch.float32)
        root_change = self.settings.correction_smoothing * (root.numpy() - reference_root - self.root_correction)
        length = np.linalg.norm(root_change)
        root_change *= min(1, self.settings.max_root_correction_step_m / max(length, 1e-12))
        self.root_correction += root_change
        translation = reference_root + self.root_correction
        # Retain the upstream height solution while optimizing horizontal stance.
        _, soles = self.foot.forward(refined[None])
        translation[1] = float(reference_low.min()) - float(soles[..., 1].min())
        return refined, torch.tensor(translation, dtype=torch.float32)

    def _contacts(self, feet, low):
        settings = self.settings
        velocity = (feet - self.previous_feet) * settings.fps
        speed = np.linalg.norm(velocity[:, (0, 2)], axis=1)
        vertical = np.abs((low - self.previous_low) * settings.fps)
        near = low <= self.plane + settings.contact_height_m
        enter = near & (speed < settings.enter_speed_m_s) & (vertical < settings.vertical_speed_m_s)
        leave = (~near | (speed > settings.leave_speed_m_s)
                 | (vertical > settings.vertical_speed_m_s * 2))
        displacement = np.linalg.norm((feet - self.anchors)[:, (0, 2)], axis=1)
        leave |= self.active & (displacement > settings.max_anchor_distance_m)
        self.enter_count = np.where(enter, self.enter_count + 1, 0)
        self.leave_count = np.where(leave, self.leave_count + 1, 0)
        active = np.where(self.active, self.leave_count < settings.release_frames,
                          self.enter_count >= settings.confirm_frames)
        newly_active = active & ~self.active
        mujoco.mj_kinematics(self.model, self.data)
        for foot in np.flatnonzero(newly_active):
            self.anchors[foot] = self.data.xpos[self.body_ids[(10, 11)[foot]]]
        self.active = active
        return speed

    def _solve(self, P, linear, A, lower, upper):
        if self.solver is None:
            rows, cols = np.triu_indices(self.dimension)
            pattern = sparse.csc_matrix((P[rows, cols], (rows, cols)), shape=P.shape)
            self.p_rows = pattern.indices.copy()
            self.p_cols = np.repeat(np.arange(self.dimension), np.diff(pattern.indptr))
            self.a_rows = A.indices.copy()
            self.a_cols = np.repeat(np.arange(self.dimension), np.diff(A.indptr))
            self.solver = osqp.OSQP()
            self.solver.setup(P=pattern, q=linear, A=A, l=lower, u=upper, verbose=False,
                              eps_abs=1e-4, eps_rel=1e-4, max_iter=2000, polishing=False)
        else:
            self.solver.update(Px=P[self.p_rows, self.p_cols], q=linear, Ax=A.data, l=lower, u=upper)
        solution = self.solver.solve(raise_error=False)
        if solution.info.status_val not in (1, 2) or solution.x is None or not np.isfinite(solution.x).all():
            raise RuntimeError(f"Physics QP failed: {solution.info.status}")
        return solution.x

    def _substep(self, reference, reference_feet, reference_low):
        settings, data, model = self.settings, self.data, self.model
        mujoco.mj_forward(model, data)
        delta = np.empty(self.nv)
        mujoco.mj_differentiatePos(model, delta, 1.0, data.qpos, reference)
        desired = delta / self.dt ** 2 - data.qvel / self.dt
        desired = np.clip(desired, -settings.max_acceleration, settings.max_acceleration)
        diagonal = np.full(self.nv, settings.pose_weight)
        diagonal[:3] = settings.root_weight
        diagonal[3:6] *= 4
        P = np.diag(np.r_[diagonal, np.full(8, settings.force_weight)])
        linear = np.r_[-diagonal * desired, np.zeros(8)]
        positions = data.xpos[self.body_ids[[10, 11]]]
        for foot, joint in enumerate((10, 11)):
            body = self.body_ids[joint]
            mujoco.mj_jacBody(model, data, self.jacobian[foot], None, body)
            mujoco.mj_jacDot(model, data, self.jacobian_dot[foot], None, positions[foot], body)
            if self.active[foot]:
                J = self.jacobian[foot]
                Jdot = self.jacobian_dot[foot]
                velocity = J @ data.qvel
                target_position = self.anchors[foot].copy()
                target_position[1] = reference_feet[foot, 1]
                target = (target_position - positions[foot]) / self.dt ** 2 - velocity / self.dt
                target -= Jdot @ data.qvel
                P[:self.nv, :self.nv] += settings.contact_weight * J.T @ J
                linear[:self.nv] -= settings.contact_weight * J.T @ target

        try:
            mujoco.mj_fullM(model, data, self.mass_matrix)
        except TypeError:
            mujoco.mj_fullM(model, self.mass_matrix, data.qM)
        torque_map = np.c_[self.mass_matrix, -self.jacobian.reshape(6, self.nv).T @ self.force_basis]
        torque_weights = np.r_[np.full(6, settings.residual_force_weight), np.full(self.nv - 6, settings.torque_weight)]
        P += torque_map.T @ (torque_weights[:, None] * torque_map)
        linear += torque_map.T @ (torque_weights * data.qfrc_bias)
        P += np.eye(self.dimension) * 1e-8

        lower = np.r_[np.full(self.nv, -settings.max_acceleration), np.zeros(8)]
        force_upper = np.repeat(np.where(self.active, settings.body_mass_kg * 9.81 * 2, 0), 4)
        upper = np.r_[np.full(self.nv, settings.max_acceleration), force_upper]
        # Two fixed-pattern unilateral foot-plane rows, linearized at the toes.
        floor_rows = np.zeros((2, self.dimension))
        floor_rows[:, :self.nv] = self.jacobian[:, 1]
        current_low = positions[:, 1] + reference_low - reference_feet[:, 1]
        vertical_velocity = self.jacobian[:, 1] @ data.qvel
        floor_bound = (self.plane - 0.005 - current_low - vertical_velocity * self.dt) / self.dt ** 2
        floor_bound -= self.jacobian_dot[:, 1] @ data.qvel
        # Explicit zeros preserve the OSQP constraint sparsity across frames.
        row_ids = np.r_[np.arange(self.dimension), np.repeat([self.dimension, self.dimension + 1], self.dimension)]
        col_ids = np.r_[np.arange(self.dimension), np.tile(np.arange(self.dimension), 2)]
        values = np.r_[np.ones(self.dimension), floor_rows.ravel()]
        A = sparse.csc_matrix((values, (row_ids, col_ids)), shape=(self.dimension + 2, self.dimension))
        lower = np.r_[lower, floor_bound]
        upper = np.r_[upper, [np.inf, np.inf]]
        solution = self._solve(P, linear, A, lower, upper)
        data.qvel += solution[:self.nv] * self.dt
        mujoco.mj_integratePos(model, data.qpos, data.qvel, self.dt)
        mujoco.mj_normalizeQuat(model, data.qpos)
        return float(np.linalg.norm((torque_map @ solution + data.qfrc_bias)[:6]))

    def update(self, pose, translation):
        pose = np.asarray(torch.as_tensor(pose).cpu(), dtype=float)
        translation = np.asarray(torch.as_tensor(translation).cpu(), dtype=float)
        if pose.shape != (24, 3, 3) or translation.shape != (3,):
            raise ValueError("Expected local rotations [24,3,3] and translation [3]")
        if not np.isfinite(pose).all() or not np.isfinite(translation).all():
            raise ValueError("Nonfinite physics input")
        reference = self.configuration(pose, translation)
        feet, low = self._reference_geometry(pose, translation)
        self.frames += 1
        residual = 0.0
        speed = np.zeros(2)
        if self.previous_reference is None:
            self.data.qpos[:] = reference
            self.plane = float(low.min())
            mujoco.mj_forward(self.model, self.data)
        else:
            # The initial predicted floor can be too high; only revise it downward.
            self.plane = min(self.plane, float(low.min()))
            speed = self._contacts(feet, low)
            difference = np.empty(self.nv)
            mujoco.mj_differentiatePos(self.model, difference, 1.0, self.previous_reference, reference)
            try:
                for step in range(1, self.settings.substeps + 1):
                    target = self.previous_reference.copy()
                    mujoco.mj_integratePos(self.model, target, difference, step / self.settings.substeps)
                    residual = self._substep(target, feet, low)
            except RuntimeError:
                # Reset failed internal state to the current reference before output filtering.
                self.failures += 1
                self.data.qpos[:] = reference
                self.data.qvel[:] = 0
                self.active[:] = False
                self.solver = None
        self.previous_reference = reference
        self.previous_feet = feet
        self.previous_low = low
        self.last_info = {"active": self.active.copy(), "plane_y_m": self.plane,
                          "raw_foot_speed_m_s": speed, "residual_force_norm": residual,
                          "qp_failures": self.failures}
        return (*self._guarded_output(pose, translation, low), self.last_info)

    def config(self):
        return {"method": "globalpose_inspired_contact_inverse_dynamics_qp",
                "backend": "mujoco+osqp", "uses_gt": False,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "smpl_sha256": self.smpl_sha256,
                "inertia": "SMPL area-weighted surface mass approximation",
                "output_guard": "causal correction smoothing; preserve input lowest-foot world height",
                "settings": asdict(self.settings)}
