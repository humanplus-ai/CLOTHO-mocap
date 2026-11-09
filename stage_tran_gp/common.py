"""Coordinate and checkpoint contract shared by the new entry points."""
from pathlib import Path
import hashlib
import os

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parent
CONTACT_JOINTS = (0, 10, 11, 22, 23)
CONTACT_NAMES = ("pelvis", "left_foot", "right_foot", "left_hand", "right_hand")
REDUCED_JOINTS = (1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19)
IMU_JOINTS = (18, 19, 16, 17, 12, 4, 5, 1, 2, 0)
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
DEFAULT_SMPL = PROJECT / "models/SMPL_male.pkl"
DEFAULT_WEIGHTS = PACKAGE / "assets/vrnet_10imu.pt"
DEFAULT_SOURCE_WEIGHTS = PROJECT.parent.parent / "GlobalPose/data/weights_amass/Full-GR-OV/full/weights.pt"
DEFAULT_RECORDING = PROJECT.parent.parent / "ClothData/10IMU/BlueOutfit/session_20261018_152655"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(value):
    """Accept the same CLI paths in Windows Python and WSL Python."""
    value = str(value)
    if os.name != "nt" and len(value) > 2 and value[1] == ":":
        value = "/mnt/" + value[0].lower() + value[2:].replace("\\", "/")
    return Path(value)


def windows_path(value):
    value = str(Path(value).resolve())
    if value.startswith("/mnt/") and len(value) > 6:
        return value[5].upper() + ":/" + value[7:]
    return value
