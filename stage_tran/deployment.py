"""Named runtime manifests and checkpoint contracts for StageTran deployment."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROFILES = {"current": "CURRENT.json", "fivepoint": "FIVEPOINT.json"}
FIVEPOINT_JOINTS = (0, 10, 11, 22, 23)


def _validate_fivepoint_manifest(manifest):
    expected = {"input_size": 276, "output_size": 9, "fps": 30.0, "window_len": 30}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Five-point deployment requires {key}={value}")
    if tuple(manifest.get("stationary_joints", ())) != FIVEPOINT_JOINTS:
        raise ValueError("Five-point deployment requires stationary joints (0, 10, 11, 22, 23)")


def load_deployment(profile="current", *, root=None, require_geometry=True):
    """Read a named manifest and verify only the assets required by its caller."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown StageTran profile {profile!r}; choose current or fivepoint")
    root = ROOT if root is None else Path(root)
    manifest = json.loads((root / PROFILES[profile]).read_text(encoding="utf-8"))
    if profile == "fivepoint":
        _validate_fivepoint_manifest(manifest)
    assets = [manifest["base_checkpoint"]]
    if require_geometry:
        assets.append(manifest["geometry_checkpoint"])
    for name in assets:
        expected = manifest["sha256"][name]
        digest = hashlib.sha256()
        with (root / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"StageTran {profile} weight checksum mismatch: {root / name}")
    return manifest


def validate_model_profile(model, manifest, *, profile):
    """Reject a legacy or incompatible model selected by the five-point profile."""
    if profile != "fivepoint":
        return
    _validate_fivepoint_manifest(manifest)
    settings = model.sequence_config
    if model.input_size != 276 or model.output_size != 9:
        raise ValueError("Five-point deployment requires a 276-input, 9-output checkpoint")
    if tuple(model.stationary_joints) != FIVEPOINT_JOINTS:
        raise ValueError("Five-point checkpoint stationary joint order does not match deployment")
    if settings.get("fps") != 30.0 or settings.get("window_len") != 30:
        raise ValueError("Five-point checkpoint requires 30 Hz and 30-frame causal windows")
