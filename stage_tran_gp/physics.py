"""GlobalPose double tracking with the original carticulate dynamics model.

Adapted from local GlobalPose/nets/full_GR_OV.py:Full_GR_OV_10. No V3,
foot-height observer, body anchor, or post-integration root-height override.
"""
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import tempfile

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import block_diag
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation

from .common import CONTACT_JOINTS, PACKAGE, sha256


@dataclass
class PhysicsSettings:
    # Preserve the former dimensionless PD gains at twice the integration step.
    # This reduces continuous-time tracking bandwidth; validate pose response.
    dt: float = 1 / 30
    mu: float = .7
    kp_pose: float = 900
    kd_pose: float = 30
    kp_tran: float = 900
    kd_tran: float = 30
    beta_torque: float = 1e-3 / 80
    beta_extforce: float = .4
    stationary_threshold: float = .7
    residual_threshold: float = 400
    residual_ratio: float = .6
    confirm_frames: int = 3  # ceil((5 / 60) * 30): 100 ms, formerly 83 ms
    lsqr_damp: float = .01
    qddot_limit: float = 500


def load_dynamic_model(smpl_path):
    """CPU construction, cached by asset hash; identical zero-shape properties."""
    import carticulate as cart
    import torch
    import articulate as art
    digest = sha256(smpl_path)
    cache = PACKAGE / "assets" / ("dynamics_" + digest[:16] + "_002.npz")
    if not cache.is_file():
        body = art.ParametricModel(str(smpl_path), device=torch.device("cpu"))
        shape = torch.zeros(10)
        mass, com, inertia = body.physical_properties(shape, res=.02)
        bone = body.joint_position_to_bone_vector(body.get_zero_pose_joint_and_vertex(shape)[0])[0]
        values = dict(mass=mass.numpy(), com=com.numpy(), inertia=inertia.numpy(),
                      bone=bone.numpy(), parent=np.array([-1] + body.parent[1:]), smpl_sha256=digest)
        if not all(np.isfinite(values[key]).all() for key in ("mass", "com", "inertia", "bone")):
            raise RuntimeError("Invalid SMPL physical properties")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(cache.parent), suffix=".npz", delete=False) as temp:
            temporary = temp.name
            np.savez(temp, **values)
        os.replace(temporary, str(cache))
    with np.load(str(cache)) as data:
        if str(data["smpl_sha256"]) != digest:
            raise ValueError("Dynamics cache does not match SMPL")
        armature = cart.DynamicArmature()
        armature.n_joints = 24
        armature.name = "stage_tran_gp"
        armature.parent = data["parent"].tolist()
        armature.gravity = np.array((0., -9.8, 0.))
        for key in ("bone", "mass", "com", "inertia"):
            setattr(armature, key, data[key].copy())
    return cart.DynamicModel(armature)


class DoubleTrackingPhysics:
    def __init__(self, smpl_path, settings=None):
        self.settings = settings or PhysicsSettings()
        self.model = load_dynamic_model(smpl_path)
        mu = self.settings.mu
        self.friction_basis = np.array([[mu, -mu, 0, 0], [1, 1, 1, 1], [0, 0, mu, -mu]]) / np.sqrt(1 + mu * mu)
        self.rotation_tracking = np.hstack((np.zeros((72, 3)), np.eye(72)))
        self.reset()

    def reset(self):
        self.initialized = False
        self.contact = np.zeros(5, dtype=bool)
        self.counter = np.zeros(5, dtype=int)
        self.floor_y = None
        self.qp_failures = 0

    def explain_force(self, contact, jacobian, positions, residual):
        if not contact.any():
            return np.zeros((5, 3)), float(np.linalg.norm(residual)), True
        indices = np.flatnonzero(contact)
        bases, bounds = [], []
        for i in indices:
            # Both hands can grasp. The local reference's `i > 3` excluded left.
            grasp = i >= 3 and positions[i, 1] > self.floor_y + .15
            bases.append(np.eye(3) if grasp else self.friction_basis)
            bounds.append(np.full(3, -np.inf) if grasp else np.zeros(4))
        basis = block_diag(*bases)
        root_jacobian = jacobian.reshape(5, 3, 75)[contact, :, :6].reshape(-1, 6)
        jtb = root_jacobian.T @ basis
        problem = osqp.OSQP()
        problem.setup(P=sparse.csc_matrix(jtb.T @ jtb + self.settings.beta_extforce * np.eye(jtb.shape[1])),
                      q=-jtb.T @ residual, A=sparse.eye(jtb.shape[1], format="csc"),
                      l=np.concatenate(bounds), u=np.full(jtb.shape[1], np.inf), verbose=False)
        solution = problem.solve()
        valid = solution.info.status_val in (1, 2) and solution.x is not None and np.isfinite(solution.x).all()
        if not valid:
            self.qp_failures += 1
            return np.zeros((5, 3)), float(np.linalg.norm(residual)), False
        force = np.zeros((5, 3))
        force[indices] = (basis @ solution.x).reshape(-1, 3)
        return force, float(np.linalg.norm(jtb @ solution.x - residual)), True

    def _solve_tracking(self, jacobian, jdot_qdot, mass, h, angular, linear, weights, torque, factor):
        scale = np.sqrt(self.settings.beta_torque * factor)
        a = np.vstack((self.rotation_tracking, weights[:, None] * jacobian, scale * mass))
        b = np.concatenate((angular, weights * (linear.ravel() - jdot_qdot), scale * (-h + torque)))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError("Non-finite dynamics input; tracking stopped")
        result = lsqr(sparse.csc_matrix(a), b, damp=self.settings.lsqr_damp, iter_lim=100)
        qddot = result[0]
        if not np.isfinite(qddot).all():
            raise RuntimeError("Non-finite dynamics solution; tracking stopped")
        limit = self.settings.qddot_limit
        clipped = int(np.count_nonzero(np.abs(qddot) > limit))
        return np.clip(qddot, -limit, limit), clipped, int(result[1])

    def update(self, pose, velocity, points, probability):
        s = self.settings
        pose = np.asarray(pose, dtype=np.float64)
        velocity = np.asarray(velocity, dtype=np.float64)
        points = np.asarray(points, dtype=np.float64)
        probability = np.asarray(probability, dtype=np.float64)
        if not all(np.isfinite(x).all() for x in (pose, velocity, points, probability)):
            raise ValueError("Non-finite physics packet")
        if not self.initialized:
            # User's sequence starts standing on a flat floor. Set the origin
            # once from native toe joints, then retain this plane throughout.
            self.model.set_state_R(pose, np.zeros(3), np.zeros(75))
            self.floor_y = float(min(self.model.get_position(10)[1], self.model.get_position(11)[1]))
            self.initialized = True
            return self._result(np.zeros((5, 3)), 0., 0., 0, [0, 0])
        current_pose, root, qdot = self.model.get_state_R()
        current = np.vstack([self.model.get_position(j) for j in CONTACT_JOINTS])
        speed = np.vstack([self.model.get_linear_velocity(j) for j in CONTACT_JOINTS])
        jacobian = np.vstack([self.model.get_linear_Jacobian(j) for j in CONTACT_JOINTS])
        jdot = np.vstack([self.model.get_linear_Jacobian_dot(j) for j in CONTACT_JOINTS]) @ qdot
        mass = self.model.mass_matrix()
        h = self.model.inverse_dynamics(np.zeros(75))
        stationary = probability > s.stationary_threshold
        weight = np.clip(5 * probability - 3, 0, 1)[:, None]
        angular = s.kp_pose * Rotation.from_matrix(current_pose.swapaxes(-1, -2) @ pose).as_rotvec().ravel() - s.kd_pose * qdot[3:]
        desired = root + velocity * s.dt + points
        desired = desired * (1 - weight) + current * weight
        linear = s.kp_tran * (desired - current) - s.kd_tran * speed
        weights = np.ones((5, 3))
        weights[self.contact] *= 10
        weights = np.sqrt(weights.ravel())
        free_acc, clips1, stop1 = self._solve_tracking(jacobian, jdot, mass, h, angular, linear, weights, np.zeros(75), 1)
        residual = mass[:6] @ free_acc + h[:6]

        # Pelvis support proxy, exactly the 15 cm offset used by GlobalPose.
        current[0, 1] -= .15
        desired[0, 1] -= .15
        contact = stationary & (self.contact | (current[:, 1] < self.floor_y + .05))
        if contact.any():
            vertical_distance = np.abs(current[contact, None, 1] - current[None, :, 1])
            contact |= stationary & (vertical_distance.min(axis=0) < .05)
        potential = stationary & ~contact
        if contact[0] or potential[0]:
            angles = []
            for hip, knee in ((1, 4), (2, 5)):
                leg = self.model.get_position(knee) - self.model.get_position(hip)
                angles.append(np.arccos(np.clip(-leg[1] / max(np.linalg.norm(leg), 1e-8), -1, 1)))
            if min(angles) < np.pi / 4:
                contact[0] = potential[0] = False
        force, error, _ = self.explain_force(contact, jacobian, current, residual)
        for i in np.argsort(current[:, 1]):
            if error > s.residual_threshold and potential[i]:
                trial = contact.copy()
                trial[i] = True
                new_force, new_error, valid = self.explain_force(trial, jacobian, current, residual)
                self.counter[i] = self.counter[i] + 1 if valid and new_error / error < s.residual_ratio else 0
                if self.counter[i] >= s.confirm_frames:
                    contact, force, error = trial, new_force, new_error
            else:
                self.counter[i] = 0
        near_ground = desired[:, 1] < self.floor_y + .15
        on_floor = contact & near_ground
        floor_retention = .9 ** (s.dt * 60)
        desired[on_floor, 1] = floor_retention * desired[on_floor, 1] + (1 - floor_retention) * self.floor_y
        desired[:, 1] = np.maximum(desired[:, 1], self.floor_y)
        linear = s.kp_tran * (desired - current) - s.kd_tran * speed
        torque = jacobian.T @ force.ravel()
        acceleration, clips2, stop2 = self._solve_tracking(jacobian, jdot, mass, h, angular, linear, weights, torque, 3)
        self.model.update_state(acceleration, s.dt)
        self.contact = contact
        return self._result(force, float(np.linalg.norm(residual)), error, clips1 + clips2, [stop1, stop2])

    def resume(self, pose):
        """Restart dynamics after an IMU outage without integrating across it.

        Keeps the horizontal root position and the floor plane, zeroes all
        velocities and clears contacts. Like initialization, it assumes the
        lowest toe is on the floor when measurements return.

        @param pose Local joint rotations [24, 3, 3] of the first measured frame.
        @returns The same result dictionary as update().
        """
        if not self.initialized:
            raise RuntimeError("Physics must be initialized before resuming")
        pose = np.asarray(pose, dtype=np.float64)
        if not np.isfinite(pose).all():
            raise ValueError("Non-finite physics packet")
        _, root, _ = self.model.get_state_R()
        root = np.array([root[0], 0., root[2]])
        self.model.set_state_R(pose, root, np.zeros(75))
        root[1] = self.floor_y - min(self.model.get_position(10)[1], self.model.get_position(11)[1])
        self.model.set_state_R(pose, root, np.zeros(75))
        self.contact[:] = False
        self.counter[:] = 0
        return self._result(np.zeros((5, 3)), 0., 0., 0, [0, 0])

    def _result(self, forces, residual, error, clipped, stops):
        pose, root, qdot = self.model.get_state_R()
        if not all(np.isfinite(x).all() for x in (pose, root, qdot)):
            raise RuntimeError("Native dynamics produced non-finite state")
        return dict(pose=pose.tolist(), translation=root.tolist(), diagnostics=dict(
            physics_fps=round(1 / self.settings.dt), physics_dt=self.settings.dt, floor_y=self.floor_y, contact=self.contact.tolist(), forces=forces.tolist(),
            contact_counter=self.counter.tolist(), residual=residual, unexplained_residual=error,
            qddot_clipped=clipped, lsqr_stop=stops, qp_failures=self.qp_failures))
