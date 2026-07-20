"""Shared configuration for submission_release scripts."""
import os

_BASE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_BASE)


# =============================================================================
# process_data.py
# =============================================================================

# --- cano supervised cache (10IMU noisy + clean) ---
PROCESS_DATA_ROOT = r"C:\Users\15482\Desktop\ClothData\10IMU\train"
PROCESS_CACHE_SAVE_DIR = os.path.join(_REPO_ROOT, "data")
PROCESS_DATASET_NAME = "10IMU"

# --- AE pretraining data (10IMU unsupervised + AMASS) ---
# 10IMU real (noisy only, no clean target): walks leaf folders with acc.pt / rot.pt
AE_10IMU_DATA_ROOT = r"C:\Users\15482\Desktop\ClothData\10IMU\train"
AE_10IMU_SAVE_DIR = os.path.join(_REPO_ROOT, "data", "10IMU_100h_wo_w")
AE_10IMU_DATASET_NAME = "real"

# AMASS synthetic: single folder with vacc.pt / vrot.pt (list of per-seq tensors, 60fps)
AE_AMASS_DATA_ROOT = r"C:\Users\15482\Desktop\ClothData\AMASS_10"
AE_AMASS_SAVE_DIR = os.path.join(_REPO_ROOT, "data", "amass_wo_w")
AE_AMASS_DATASET_NAME = "amass_wo_w"
AE_AMASS_DOWNSAMPLE_STEP = 2  # 60fps -> 30fps


# =============================================================================
# train_ae.py  (IMU autoencoder pretraining, single-GPU)
# =============================================================================

_AE_DATA = os.path.join(_REPO_ROOT, "data", "10IMU_100h_wo_w")
_AE_AMASS = os.path.join(_REPO_ROOT, "data", "amass_wo_w")

AE_CACHE_PATHS = [
    os.path.join(_AE_DATA, f"real_masked_mode{i}.pt") for i in range(7)
] + [
    os.path.join(_AE_AMASS, f"amass_wo_w_masked_mode{i}.pt") for i in range(7)
]

AE_SAVE_DIR = os.path.join(_BASE, "checkpoints", "encoder_pretrain")
AE_LOG_NAME = "imu_ae_train"

AE_WINDOW_LEN = 30
AE_STRIDE = 15
AE_EPOCHS = 30
AE_BATCH_SIZE = 256
AE_ACCUM_STEPS = 1
AE_NUM_WORKERS = 16
AE_WEIGHT_DECAY = 1e-4
AE_GRAD_CLIP = 1.0
AE_USE_AMP = True

AE_D_MODEL = 384
AE_NHEAD = 8
AE_ENC_LAYERS = 4
AE_DEC_LAYERS = 1
AE_DROPOUT = 0.1

AE_BASE_LR = 1e-4
AE_BASE_BATCH = 64
AE_LR_MAX = 3e-4
AE_MIN_LR = 1e-5
AE_WARMUP_EPOCHS = 10
AE_SCALE_WITH_ACCUM = True
AE_USE_COSINE_LR = False

AE_LAMBDA_VISIBLE = 0.1
AE_LAMBDA_PHYS = 0.05
AE_USE_Z_LOSS = False

AE_FRAME_MASK_RATIO = 0.1
AE_FRAME_MASK_CONTIGUOUS = False
AE_APPLY_FRAME_MASK_IN_VAL = False

AE_VAL_SAMPLES = 8192
AE_VAL_BATCH_SIZE = 32
AE_VAL_INTERVAL = 5

AE_SAVE_EVERY = 1
AE_SAVE_BEST = True
AE_SAVE_EVERY_STEPS = 200
AE_BEST_NAME = "imu_ae_best.pth"
AE_LAST_NAME = "imu_ae_last.pth"
AE_MID_NAME = "imu_ae_mid.pth"

AE_RESUME = False
AE_RESUME_PATH = None
AE_RESUME_LOG = False
AE_LOG_PATH = None

AE_SKIP_IF_LOSS_GT = 5.0
AE_SKIP_IF_GRAD_NORM_GT = 50.0
AE_NAN_INF_GUARD = True

AE_CACHE_KEEP_RATIO = 0.7
AE_CACHE_KEEP_SEED = 2025


# =============================================================================
# train_cano.py  (IMU canonicalization training)
# =============================================================================

# scratch      - IMUCanonicalization, random encoder init
# finetune     - IMUCanonicalization, load pretrained encoder from CANO_AE_CKPT_PATH
# wo_condition - IMUCanonicalizationNoCondTokNoAdaLN, load pretrained encoder (default)
# wo_encoder   - IMUCanonicalizationNoEncoder, no encoder branch
CANO_TRAIN_MODE = "finetune"
CANO_MODEL_SIZE = "B"

CANO_TRAIN_CACHE_PATHS = [
    os.path.join(_REPO_ROOT, "data", "10IMU_randommode_tightfull_7.07h.pt"),
]
CANO_VAL_CACHE_PATHS = [
    os.path.join(_REPO_ROOT, "data", "10IMU_val_randommode_tightfull.pt"),
]

CANO_SAVE_DIR = os.path.join(_BASE, "checkpoints", "submission_cano")
CANO_LOG_NAME = "cano_single_stage"

CANO_WINDOW_LEN = 30
CANO_STRIDE = 10
CANO_EPOCHS = 120
CANO_BATCH_SIZE = 128
CANO_GRAD_ACCUM_STEPS = 2
CANO_LR_HEAD = 5e-4
CANO_LR_ENC = 5e-5
CANO_WARMUP_EPOCHS = 10
CANO_MIN_LR_SCALE = 0.002
CANO_LR_T = 200
CANO_VAL_INTERVAL = 5
CANO_VAL_SAMPLES = 8192
CANO_NUM_WORKERS = 10
CANO_USE_DDP = False
CANO_RESUME = False
CANO_RESUME_CKPT = None
CANO_RESUME_LOG = False
CANO_LOG_PATH = None
CANO_FREEZE_ENCODER = False
CANO_AE_CKPT_PATH = os.path.join(AE_SAVE_DIR, AE_BEST_NAME)

CANO_TRAIN_MODES = ("scratch", "finetune", "wo_condition", "wo_encoder")
CANO_ENCODER_MODES = ("finetune", "wo_condition")
