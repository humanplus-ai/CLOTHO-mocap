"""
Local paths and run settings for `submission_release`.

`eval_data/category_*` is produced by `tools/copy_eval_subset_to_submission.py` (acc / rot / pose / tran only).
For full metric evaluation (vacc_10 / vrot_10), run `synth_vacc_vrot.py` or place GT tensors in each leaf folder.
"""
import os

_BASE = os.path.dirname(os.path.abspath(__file__))

WEIGHT_PATH = os.path.join(_BASE, "weights", "model_state.pth")
MODEL_SIZE = "B"
RUN_TAG = "run_v1"

# Keys align with the subset copy script: category_01 .. category_05 (generic splits).
RUN_SETS = (
    "Green_10",
    "Taichi_10",
    "White_10",
    "Purple_6",
    "TShirt_4",
)

EVAL_SUITE = {
    "Green_10": {
        "root_path": os.path.join(_BASE, "eval_data", "Green_10"),
        "imu_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "combo": None,
        "log_file": os.path.join(_BASE, "logs", "Green_10.log"),
    },
    "Taichi_10": {
        "root_path": os.path.join(_BASE, "eval_data", "Taichi_10"),
        "imu_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "combo": None,
        "log_file": os.path.join(_BASE, "logs", "Taichi_10.log"),
    },
    "White_10": {
        "root_path": os.path.join(_BASE, "eval_data", "White_10"),
        "imu_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "combo": None,
        "log_file": os.path.join(_BASE, "logs", "White_10.log"),
    },
    "Purple_6": {
        "root_path": os.path.join(_BASE, "eval_data", "Purple_6"),
        "imu_ids": [0, 1, 5, 6, 4, 9],
        "combo": [0, 1, 4, 5, 2, 7],
        "log_file": os.path.join(_BASE, "logs", "Purple_6.log"),
    },
    "TShirt_4": {
        "root_path": os.path.join(_BASE, "eval_data", "TShirt_4"),
        "imu_ids": [2, 3, 4, 9],
        "combo": None,
        "log_file": os.path.join(_BASE, "logs", "TShirt_4.log"),
    },
}

SLOT_LABELS = [f"S{i:02d}" for i in range(10)]
DEFAULT_CHUNK_LEN = 30
DEFAULT_HOP = 10
