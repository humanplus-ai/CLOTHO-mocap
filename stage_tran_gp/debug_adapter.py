"""Connect the original debug viewer flow to the trained GP tracker."""
from types import SimpleNamespace

import numpy as np
import torch

from .common import local_path, sha256
from .features import valid_rotations
from .tracker import GlobalPoseTracker


class DebugGPAdapter:
    """Small adapter for the original debug script's predictor interface."""
    def __init__(self, smpl_model, checkpoint, *, cano_checkpoint, lip_checkpoint,
                 device="cpu", physics="auto", physics_python=None, save_predictions=None, upstream_hashes=None, network=None):
        checkpoint = local_path(checkpoint)
        bundle = (torch.load(str(checkpoint), map_location="cpu", weights_only=True) if network is None
                  else {"model_metadata": network.metadata})
        metadata = bundle.get("model_metadata", {})
        # Upstream hashes describe training provenance, not the GP input shape.
        # CANO/LIP variants still supply the same IMU/pose feature contract.
        self.upstream_mismatches = []
        for key, value in (("cano_checkpoint_sha256", cano_checkpoint),
                           ("lip_checkpoint_sha256", lip_checkpoint)):
            actual = (upstream_hashes[key.split("_")[0]] if upstream_hashes is not None
                      else sha256(local_path(value)) if metadata.get(key) else None)
            if metadata.get(key) and metadata[key] != actual:
                self.upstream_mismatches.append(key)
        if self.upstream_mismatches:
            print("[GP] Upstream weights differ from GP training metadata: "
                  + ", ".join(self.upstream_mismatches)
                  + ". Continuing with selected weights; prediction accuracy may differ.", flush=True)
        # Geometry changes also affect the dynamics model; keep this separate
        # from substituting an upstream neural checkpoint.
        if metadata.get("smpl_sha256") and metadata["smpl_sha256"] != sha256(local_path(smpl_model)):
            raise ValueError("GP checkpoint requires a different smpl_sha256; select matching SMPL geometry")
        self.save_predictions = local_path(save_predictions) if save_predictions else None
        if self.save_predictions and self.save_predictions.exists():
            raise FileExistsError(f"Prediction output already exists: {self.save_predictions}")
        self.tracker = GlobalPoseTracker(smpl_model, checkpoint, fps=30, device=device,
                                         physics=physics, physics_python=physics_python, network=network)
        self.closed = False
        self.config = {"fps": 30}
        self.pose_guard = SimpleNamespace(previous=None)
        self.last_result = None
        self.rows = []
        self.frames = 0
        source = f"ONNX bundle={network.directory}" if network is not None else f"weights={checkpoint}"
        print(f"[GP debug] {source}; predictor={self.tracker.network.fps} Hz, physics=30 Hz", flush=True)

    def reset(self):
        self.tracker.reset()
        self.pose_guard.previous = None
        self.last_result = None
        self.rows = []
        self.frames = 0

    @torch.inference_mode()
    def step_with_pose_predictor(self, predict, acc_world, imu_rotation):
        acc = torch.as_tensor(acc_world).detach().cpu()
        rot = torch.as_tensor(imu_rotation).detach().cpu()
        if not torch.isfinite(acc).all() or not valid_rotations(rot.numpy(), 10):
            result = self.tracker.hold_invalid()
        else:
            pose, _ = predict(acc_world, imu_rotation)
            if not valid_rotations(pose.detach().cpu().numpy(), 24):
                self.tracker.failed = True
                raise RuntimeError("LIP produced an invalid pose; reset tracking")
            result = self.tracker.update(pose, acc_world, imu_rotation)
            self.pose_guard.previous = pose.detach().clone()
        if result is None:
            raise ValueError("Cannot initialize GP from an invalid packet")
        self.last_result = result
        self.frames += 1
        return result

    def hold(self, long_outage):
        """Freeze display while IMU data is unmeasured or FGP is refilling.

        @param long_outage False for gaps of at most SHORT_GAP_FRAMES; True
            restarts tracking on the next measured frame.
        @returns Held result, or None before the first result.
        """
        result = self.tracker.hold_outage() if long_outage else self.tracker.hold_invalid()
        if result is not None:
            self.last_result = result
            self.frames += 1
        return result

    def record_frame(self, result, source_frame_id):
        if self.save_predictions is None:
            return
        diag = result["diagnostics"]
        self.rows.append(dict(source_frame_ids=source_frame_id, pose=result["pose"].cpu().numpy().copy(),
                              translation=result["translation"].cpu().numpy().copy(),
                              stationary_probability=np.asarray(result["stationary_probability"]).copy(),
                              velocity_network=np.asarray(result["velocity_network"]).copy(),
                              velocity_fused=np.asarray(result["velocity_fused"]).copy(),
                              contact=diag["contact"], qp_failures=diag["qp_failures"], status=diag["status"]))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.tracker.close()
        finally:
            if self.save_predictions and self.rows:
                self.save_predictions.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation also guards against a second process
                # producing the same requested output during this run.
                with self.save_predictions.open("xb") as stream:
                    np.savez_compressed(stream, **{key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]})
                print(f"[GP debug] saved {len(self.rows)} predictions: {self.save_predictions}", flush=True)
            print(f"[GP debug] closed; displayed predictions={self.frames}", flush=True)


class HeadlessDebugViewer:
    """Matrix sink for bounded checks of the actual debug inference loop."""
    run_unity_package = False
    rotation_type = "AXIS_ANGLE"
    conn = True

    def __init__(self):
        self.frames = 0
        self.error = None

    def unity_start(self, **kwargs):
        pass

    def update_matrices(self, pose, root, gt=None, gt_root=None):
        if not torch.isfinite(pose).all() or not torch.isfinite(root).all():
            raise ValueError("Nonfinite debug prediction")
        self.frames += 1

    def finish(self, error=None):
        self.error = error

    def close(self):
        pass
