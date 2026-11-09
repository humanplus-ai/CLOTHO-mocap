"""V3 -> bounded pose hold -> foot calibration -> calibrated flat-floor feedback."""

from pathlib import Path

import torch

from .flat_plane_observer import FlatPlaneSettings, OnlineFlatPlaneCorrection
from .deployment import load_deployment, validate_model_profile
from .foot_geometry import load_geometry
from .load import load_model
from .pose_packet_guard import InvalidIMUPoseGuard, invalid_imu_packets
from .smpl import FootGeometry
from .stream import V3Stream
from .trajectory import select_foot_contacts


ROOT = Path(__file__).resolve().parent


class OnlineGuarded:
    """One aligned 30 Hz pose/IMU frame in, root-relative pose and translation out.

    Translation starts at zero after 29 warmup frames. A constant Unity display
    offset is the caller's responsibility, separate from the inference state.
    """

    def __init__(self, smpl_model=None, *, assume_flat_floor, device="cpu", profile="current",
                 trans="current", physics_python=None, cuda_graph=False):
        if trans not in ('current', 'c129'):
            raise ValueError('Trans mode must be current or c129')
        if trans == 'c129' and profile != 'fivepoint':
            raise ValueError('c129 requires the fivepoint profile')
        if trans == 'current' and assume_flat_floor is not True:
            raise ValueError("online_guarded requires an explicitly enabled flat-floor assumption")
        self.trans = trans
        self.config = load_deployment(profile, root=ROOT, require_geometry=trans == 'current')
        self.device = torch.device(device)
        smpl_model = ROOT.parent / "models" / "SMPL_male.pkl" if smpl_model is None else Path(smpl_model)
        self.foot = FootGeometry(smpl_model, self.device)
        model = load_model(ROOT / self.config["base_checkpoint"], self.device)
        validate_model_profile(model, self.config, profile=profile)
        model.enable_cuda_graph(cuda_graph)
        if trans == 'c129':
            model.sequence_config = dict(model.sequence_config)
            model.sequence_config.pop('pre_correction', None)
            model.inference_config = dict(model.inference_config, correction={})
        self.stage = V3Stream(model, self.foot.offsets, fps=self.config["fps"], window_len=self.config["window_len"])
        self.physics = None
        if trans == 'c129':
            from .physics.client import PhysicsClient
            self.physics = PhysicsClient(smpl_model, python=physics_python)
            self.physics.start()
        else:
            self.geometry, _ = load_geometry(ROOT / self.config["geometry_checkpoint"], self.device)
            self.observer = OnlineFlatPlaneCorrection(
                assume_flat_floor=True, fps=self.config["fps"],
                settings=FlatPlaneSettings(**self.config["observer_settings"]),
            )
        self.reset()

    def reset(self):
        self.stage.reset()
        if self.physics is None:
            self.observer.reset()
        else:
            self.physics.reset()
        self.pose_guard = InvalidIMUPoseGuard(self.config["max_invalid_hold_frames"])
        self.last_valid_acc = None
        self.last_valid_rotation = None
        self.last_result = None

    def _imu(self, acc_world, imu_rotation):
        acc = torch.as_tensor(acc_world, dtype=torch.float32, device=self.device)
        rotation = torch.as_tensor(imu_rotation, dtype=torch.float32, device=self.device)
        if acc.shape != (10, 3) or rotation.shape != (10, 3, 3):
            raise ValueError("Expected world acceleration [10,3] and IMU orientation [10,3,3]")
        return acc, rotation, bool(invalid_imu_packets(acc[None], rotation[None])[0])

    @torch.inference_mode()
    def step_with_pose_predictor(self, predict_pose, acc_world, imu_rotation):
        return self.finish(self.prepare(predict_pose, acc_world, imu_rotation))

    @torch.inference_mode()
    def prepare(self, predict_pose, acc_world, imu_rotation):
        """Call LIP only for valid IMU packets so its LSTM state stays valid."""
        acc, rotation, invalid = self._imu(acc_world, imu_rotation)
        if invalid:
            if self.pose_guard.previous is None:
                raise ValueError("Cannot initialize tracking from an invalid IMU packet")
            pose = self.pose_guard.previous
        else:
            pose, _ = predict_pose(acc_world, imu_rotation)
        return self.update(pose, acc_world=acc, imu_rotation=rotation, defer_physics=True)

    @torch.inference_mode()
    def update(self, pose, *, acc_world, imu_rotation, defer_physics=False):
        acc, rotation, invalid = self._imu(acc_world, imu_rotation)
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        if pose.shape != (24, 3, 3):
            raise ValueError("Expected local SMPL rotations [24,3,3]")
        guarded_pose = self.pose_guard.update(pose, invalid=invalid)
        if invalid:
            acc = self.last_valid_acc
            rotation = self.last_valid_rotation
        else:
            self.last_valid_acc = acc.clone()
            self.last_valid_rotation = rotation.clone()
        # Corrections never feed back to the pose model or V3's feature history.
        result = self.stage.update(guarded_pose, acc)
        if self.physics is not None:
            result.update(pose=guarded_pose.cpu(), translation=torch.zeros(3),
                          diagnostics={'status': 'warming_up'})
            if result['ready']:
                result['_physics_request'] = (guarded_pose.cpu().clone(), result['v_world'].clone(),
                                               result['stationary_prob'].clone(), rotation.cpu().clone())
        elif result["ready"]:
            fixed, _ = self.geometry(guarded_pose[None])
            joints, soles = self.foot.forward(fixed)
            translation, info = self.observer.update(
                result["translation_v3"].numpy(), soles[0].cpu().numpy(),
                select_foot_contacts(result["contact_prob"]).numpy(),
            )
            result.update(pose=fixed[0].cpu(), joints=joints[0].cpu(),
                          translation=torch.as_tensor(translation, dtype=torch.float32), diagnostics=info)
        else:
            joints, _ = self.foot.forward(guarded_pose[None])
            result.update(pose=guarded_pose.cpu(), joints=joints[0].cpu(),
                          translation=torch.zeros(3), diagnostics={"status": "warming_up", "plane_y_m": None})
        result["invalid_imu_held"] = invalid
        self.last_result = result
        return result if defer_physics else self.finish(result)

    def finish(self, result):
        request = result.pop('_physics_request', None)
        if request is not None:
            pose, translation, diagnostics = self.physics.step(*request)
            result.update(pose=pose, translation=translation, diagnostics=diagnostics)
        return result

    def close(self):
        if self.physics is not None:
            self.physics.close()
