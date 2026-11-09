"""V3 -> bounded pose hold -> foot calibration -> calibrated flat-floor feedback."""

import hashlib
import json
from pathlib import Path

import torch

from .flat_plane_observer import FlatPlaneSettings, OnlineFlatPlaneCorrection
from .foot_geometry import load_geometry
from .load import load_model
from .pose_packet_guard import InvalidIMUPoseGuard, invalid_imu_packets
from .smpl import FootGeometry
from .stream import V3Stream
from .runtime import place_model


ROOT = Path(__file__).resolve().parent


class OnlineGuarded:
    """One aligned 30 Hz pose/IMU frame in, root-relative pose and translation out.

    Translation starts at zero after 29 warmup frames. A constant Unity display
    offset is the caller's responsibility, separate from the inference state.
    """

    def __init__(self, smpl_model=None, *, assume_flat_floor, device="cpu"):
        if assume_flat_floor is not True:
            raise ValueError("online_guarded requires an explicitly enabled flat-floor assumption")
        self.config = json.loads((ROOT / "CURRENT.json").read_text(encoding="utf-8"))
        for name, expected in self.config["sha256"].items():
            path = ROOT / name
            with path.open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else self._hash(source)
            if actual != expected:
                raise ValueError(f"Current weight checksum mismatch: {path}")
        self.device = torch.device(device)
        # Small FK/contact/calibration operations run faster on a single CPU
        # thread; keep only the large window GRU on the caller's CUDA device.
        # Thread-count policy belongs to the application, not this library.
        self.processing_device = torch.device("cpu")
        smpl_model = ROOT.parent / "models" / "SMPL_male.pkl" if smpl_model is None else Path(smpl_model)
        self.foot = FootGeometry(smpl_model, self.processing_device)
        model = load_model(ROOT / self.config["base_checkpoint"], self.processing_device)
        place_model(model, self.device)
        self.stage = V3Stream(model, self.foot.offsets, fps=self.config["fps"],
                              window_len=self.config["window_len"], processing_device=self.processing_device)
        self.geometry, _ = load_geometry(ROOT / self.config["geometry_checkpoint"], self.processing_device)
        self.observer = OnlineFlatPlaneCorrection(
            assume_flat_floor=True, fps=self.config["fps"],
            settings=FlatPlaneSettings(**self.config["observer_settings"]),
        )
        self.reset()

    @staticmethod
    def _hash(source):
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()

    def reset(self):
        self.stage.reset()
        self.observer.reset()
        self.pose_guard = InvalidIMUPoseGuard(self.config["max_invalid_hold_frames"])
        self.last_valid_acc = None
        self.last_result = None

    def _imu(self, acc_world, imu_rotation):
        acc = torch.as_tensor(acc_world, dtype=torch.float32, device=self.device)
        rotation = torch.as_tensor(imu_rotation, dtype=torch.float32, device=self.device)
        if acc.shape != (10, 3) or rotation.shape != (10, 3, 3):
            raise ValueError("Expected world acceleration [10,3] and IMU orientation [10,3,3]")
        checked_acc, checked_rotation = acc.to(self.processing_device), rotation.to(self.processing_device)
        return acc, rotation, bool(invalid_imu_packets(checked_acc[None], checked_rotation[None])[0])

    @torch.inference_mode()
    def step_with_pose_predictor(self, predict_pose, acc_world, imu_rotation):
        """Call LIP only for valid IMU packets so its LSTM state stays valid."""
        acc, rotation, invalid = self._imu(acc_world, imu_rotation)
        if invalid:
            if self.pose_guard.previous is None:
                raise ValueError("Cannot initialize tracking from an invalid IMU packet")
            pose = self.pose_guard.previous
        else:
            pose, _ = predict_pose(acc, rotation)
        return self._update_validated(pose, acc, invalid)

    @torch.inference_mode()
    def update(self, pose, *, acc_world, imu_rotation):
        acc, _, invalid = self._imu(acc_world, imu_rotation)
        return self._update_validated(pose, acc, invalid)

    def _update_validated(self, pose, acc, invalid):
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.processing_device)
        acc = acc.to(self.processing_device)
        if pose.shape != (24, 3, 3):
            raise ValueError("Expected local SMPL rotations [24,3,3]")
        guarded_pose = self.pose_guard.update(pose, invalid=invalid)
        if invalid:
            acc = self.last_valid_acc
        else:
            self.last_valid_acc = acc.clone()
        # Corrections never feed back to the pose model or V3's feature history.
        result = self.stage.update(guarded_pose, acc)
        if result["ready"]:
            fixed, _ = self.geometry(guarded_pose[None])
            joints, soles = self.foot.forward(fixed)
            translation, info = self.observer.update(
                result["translation_v3"].numpy(), soles[0].cpu().numpy(), result["contact_prob"].numpy(),
            )
            result.update(pose=fixed[0].cpu(), joints=joints[0].cpu(),
                          translation=torch.as_tensor(translation, dtype=torch.float32), diagnostics=info)
        else:
            joints, _ = self.foot.forward(guarded_pose[None])
            result.update(pose=guarded_pose.cpu(), joints=joints[0].cpu(),
                          translation=torch.zeros(3), diagnostics={"status": "warming_up", "plane_y_m": None})
        result["invalid_imu_held"] = invalid
        self.last_result = result
        return result
