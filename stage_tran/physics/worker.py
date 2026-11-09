"""Private Windows native worker for the frozen c129 composition."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "c129"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smpl", type=Path, required=True)
    args = parser.parse_args()
    output = sys.stdout

    def send(value):
        output.write(json.dumps(value, allow_nan=False) + "\n")
        output.flush()

    with contextlib.redirect_stdout(sys.stderr):
        try:
            manifest = json.loads((ROOT / "MANIFEST.json").read_text())
            for name, digest in manifest["files"].items():
                if sha(ROOT / name) != digest:
                    raise ValueError("c129 runtime source mismatch: " + name)
            skeleton = json.loads((PACKAGE / "skeleton.json").read_text())
            if sha(args.smpl) != skeleton["smpl_sha256"]:
                raise ValueError("c129 SMPL hash mismatch")
            sys.path.insert(0, str(PACKAGE))
            import numpy as np
            import osqp.interface
            osqp.interface.OSQP_ALGEBRA_BACKEND = osqp.interface.default_algebra()
            from backend import load_backend
            from root_orientation_physics_v1 import RootOrientationPhysics
            from sole_target105_v1 import SoleTarget105
            from causal_release146_v1 import CausalRelease146
            from causal_combo153_v1 import CausalCombo153
            config = json.loads((PACKAGE / "native_config.json").read_text())
            backend = load_backend(ROOT / "native", args.smpl, 60)
            if backend.alpha_pd != 1.0:
                raise ValueError("c98 native physics identity mismatch")
            backend._target_motion_feedforward84 = True
            backend._nominal_target_motion104 = True
            backend._direct_ground_target105 = config["changes"]["direct_ground_target"]
            backend._sole_geometry_targets105 = config["changes"]["sole_geometry_targets"]
            backend._persistent_ground_clearance108 = True
            backend._clearance_release109 = True
            backend._sole_target105 = SoleTarget105(args.smpl)
            adapter = RootOrientationPhysics(backend, np.tile(np.eye(3), (1, 10, 1, 1)), .5,
                                            observation=True, tracking=False, yaw_weight=1., limb_weight=.5)

            class CurrentFrame:
                def __init__(self, pelvis=False):
                    self.pelvis, self.index, self.value = pelvis, -1, None

                def __len__(self):
                    return self.index + 1

                def __getitem__(self, index):
                    if index != self.index:
                        raise IndexError("Only the current causal frame is available")
                    return self.value[9] if self.pelvis else self.value

            adapter.rotations, adapter.limb_rotations = CurrentFrame(True), CurrentFrame()
            ik = CausalRelease146(skeleton["rest_joints"], skeleton["parents"])
            combo = CausalCombo153(skeleton["rest_joints"], skeleton["parents"])
            send(dict(ok=True, ready=True, method="c129", python=sys.version.split()[0],
                      provenance=manifest, windows_native_adapter=True, **backend.rate_metadata()))
        except Exception:
            send(dict(ok=False, error=traceback.format_exc()))
            return

        for line in sys.stdin:
            try:
                request = json.loads(line)
                request.pop("op", None)
                rotation = np.asarray(request.pop("imu_rotation"), dtype=np.float32)
                if rotation.shape != (10, 3, 3) or not np.isfinite(rotation).all():
                    raise ValueError("Invalid current IMU rotations")
                probability = np.asarray(request["contact_prob"], dtype=np.float32)
                if probability.shape != (5,):
                    raise ValueError("c129 requires five stationary probabilities")
                reset = bool(request.get("reset"))
                index = 0 if reset else adapter.frame
                for view in (adapter.rotations, adapter.limb_rotations):
                    view.index, view.value = index, rotation
                native = adapter.step(request)
                if not native.get("ok") or native.get("status") != "tracking":
                    raise RuntimeError("c129 native physics did not track")
                pose = np.asarray(native["pose"], dtype=np.float32).reshape(24, 3, 3)
                translation = np.asarray(native["translation"], dtype=np.float32)
                corrected, _ = ik.step(pose, translation, native["contact"], probability, reset=reset)
                corrected, filtered, _ = combo.step(corrected, translation, reset=reset)
                send(dict(native, pose=corrected.tolist(), translation=filtered.tolist(),
                          native_translation=native["translation"]))
            except Exception:
                send(dict(ok=False, error=traceback.format_exc()))


if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
