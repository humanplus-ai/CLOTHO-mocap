"""ONNX CPU version of FGP + LIP debug replay.

Run: python "online_fgp+LIP_debug_onnx.py"
The default B bundle matches the upstream weights required by GP.
Switch translation/physics with --translation-mode.

legacy: original StageTran + physics optimizer.
gp (default): trained GlobalPose velocity head + double-tracking physics.
"""
import sys
from pathlib import Path
import atexit

ROOT = Path(__file__).resolve().parent

sys.coinit_flags = 0  # 0 means MTA
import argparse
from collections import deque
from threading import Thread
# import onnxruntime as rt
from Socket.UDP import *
from Utils import config

from hardware_boot import receive_085_COM
from hardware_boot.receive_085_COM import *
from Aplus.tools.pd_controll import FpsController
from Aplus.tools.dataset_maker import get_time_stamp
from datetime import datetime, timedelta
import os
import time
import articulate as art
from Aplus.models import EasyLSTM

# _LIPN_ROOT = os.path.abspath(
#     os.path.join(os.path.dirname(__file__), "..", "baseline", "LIPN")
# )
# if os.path.isdir(_LIPN_ROOT) and _LIPN_ROOT not in sys.path:
#     sys.path.insert(0, _LIPN_ROOT)
from PoseReconstruction.LIP_model import BiPoser
import numpy as np
import torch
from onnx_inference import add_inference_arguments, inference_device, OnnxBundle
from stage_tran_gp.onnx_network import OnnxGPNetwork

from neural_backbone import IMUCanonicalization
from cano_model_config import CANO_SIZE_PRESETS, get_cano_size_preset
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
global BUFFER_SIZE

global CALIBRATION_DONE
global my_server
global i_session
global imu_order_clothes
global imu_order_pant
import logging

logging.basicConfig(level=logging.INFO)

CALIBRATION_DONE = False
BUFFER_SIZE = 500

clock = Clock()

device = torch.device("cpu")  # Selected after parsing the inference backend.

RUNNING = True

DENOISE_ENABLED = True
MODEL_SIZE = "B"  # S / S1 / M / B / L / XL；需匹配 DENOISE_CKPT
DENOISE_WINDOW_SIZE = 30
# 以下三项仅在 DENOISE_EVERY_FRAME=False 时使用（旧版 chunk/stride 调度）
DENOISE_CHUNK_SIZE = 4
DENOISE_STRIDE = 2
DENOISE_STEPS = 1
DENOISE_INTERVAL = 1
DENOISE_EVERY_FRAME = True
# PyTorch 2.x：首次推理会编译较慢，之后通常更快（与部分动态 shape 不兼容时可关）
DENOISE_TORCH_COMPILE = False
DENOISE_OUTPUT_MODE = "causal_ema"
DENOISE_EMA_ALPHA = 0.08
DENOISE_ACC_SCALE = 30.0
# DENOISE_CKPT = r"C:\Users\15482\Desktop\GlobalPose\data\denoised_ckpt\flowdit_ep200_ae30.pth"
DENOISE_CKPT = str(ROOT / "checkpoints/cano_B_10.63_t0_full10/cano_ep140.pth")

# LIP (BiPoser) pose model — matches LIPN 10-IMU denoised checkpoint
LIP_IMU_NUM = 10
LIP_ACC_SCALE = 30.0
LIP_NUM_JOINTS = 24
# LIP_CHECKPOINT_PATH = os.path.join(
#     "checkpoints", "LIP", "LIP_10_real_denoised_7.07_10imu_10.pth"
# )
LIP_CHECKPOINT_PATH = str(ROOT / "pose_train/runs/finetune_20261105_132143_600506/last.pth")
SMPL_MODEL_FILE = str(ROOT / "models/SMPL_male.pkl")
GP_CHECKPOINT = str(ROOT / "stage_tran_gp/training_runs/vr30_finetune_20261105_2212/vrnet_fgp_lip_30hz.pth")

# The trained GP head includes velocity fusion and native double-tracking physics.
STAGE_TRAN_CPU_THREADS = 1
STAGE_TRAN_UNITY_OFFSET = (0.0, 1.0, 0.0)
# Comparison display only. None uses GT pelvis height at the first displayed
# frame; both actors share it. The styled Unity camera looks from +Z;
# negative input X places GT on screen-left after Unity coordinate conversion.
COMPARE_ROOT_HEIGHT = None
COMPARE_GT_X_OFFSET = -1.8  # metres; matches the styled Unity camera center x=0.9

UNITY_DOUBLE_VIEW = True
PERF_PRINT_ENABLED = True
PERF_SYNC_CUDA = False  # --perf-sync: precise CUDA stage timings, adds synchronization

# 是否同步运行可视化
ShowRealtimePose = True

# 离线回放总开关；OFFLINE_PT=True 读取 acc.pt/rot.pt，否则走原 TXT 路径。
OFFLINE_MODE = True

OFFLINE_PT = True  # 原始 acc.pt/rot.pt -> 实时 FGP -> LIP，不依赖 TXT

# 离线 GT 对比：Unity global1 显示 GT 和预测。
GT_COMPARE_ENABLED = True

# 离线数据目录：PT 模式需要 acc.pt/rot.pt；GT 对比另需 pose.pt/tran.pt。
# OFFLINE_DIR = 'data/W_20260115_gxp/142222_gxp_skipRope'
OFFLINE_DIR = str(ROOT / "data/example")
# PT 数据沿用训练/评测的坐标和单位，不再执行硬件 T-pose 校准。
user_name = 'gxx'
record_id = 1
motion = 'walk'

data_save_root = ROOT / "stage_tran_gp/results/debug_entry"
output_dir = None
txt_file_sensor = None

def unity_args_setting():
    parser = argparse.ArgumentParser(description='Visual System')
    add_inference_arguments(parser, include_device=True)
    parser.set_defaults(backend="onnx", device="cpu", onnx_dir=ROOT / "models/onnx_s1")

    parser.add_argument('--mode', default=None, type=str,
                        choices=['single', 'twins', 'single_global', 'single_global_michelle', 'single_global_ybot', 'compare_global']
                        , help='single for a model ,twins for two models at the same time')

    parser.add_argument('--skeleton', default='smpl', type=str, choices=['smpl', 'h36m']
                        , help='The type of skeleton used by your data')

    parser.add_argument('--rotation_type', default='AXIS_ANGLE', type=str,
                        choices=['AXIS_ANGLE', 'DCM', 'QUATERNION', 'R6D', 'EULER_ANGLE']
                        , help='Rotation representations. Quaternions are in wxyz. Euler angles are in local XYZ.')

    parser.add_argument('--part', default='body', type=str
                        ,
                        choices=['body', 'upper_body', 'lower_body', 'head', 'spine', 'left_hand', 'right_hand',
                                 'left_leg',
                                 'right_leg', 'hands']
                        , help='You can choose the part of visualization')

    parser.add_argument("--perf-sync", action="store_true", default=PERF_SYNC_CUDA,
                        help="Synchronize CUDA for per-module wall times (profiling adds overhead)")
    parser.add_argument('--model-size', '--model_size', '--cano-model-size',
                        dest='model_size', choices=tuple(CANO_SIZE_PRESETS), default=MODEL_SIZE,
                        help='IMU canonicalization model size; must match checkpoint')
    parser.add_argument('--cano-ckpt', '--denoise-ckpt', dest='cano_ckpt',
                        default=DENOISE_CKPT, help='Canonicalization checkpoint for selected size')

    parser.add_argument('--fps', default=30, type=int, choices=[30]
                        , help='The frame rate at which the animation is played')
    parser.add_argument('--translation-mode', choices=['gp'], default='gp',
                        help='GlobalPose velocity + original native physics (deployment bundle)')
    from stage_tran.runtime import add_runtime_arguments
    add_runtime_arguments(parser, threads=STAGE_TRAN_CPU_THREADS)
    parser.add_argument('--lip-ckpt', default=LIP_CHECKPOINT_PATH)
    parser.add_argument('--gp-ckpt', default=GP_CHECKPOINT,
                        help='GP checkpoint; upstream training hashes are informational; used in gp mode')
    parser.add_argument('--offline-dir', default=OFFLINE_DIR)
    parser.add_argument('--max-frames', type=int, default=None, help='Limit offline source frames including FGP warmup')
    parser.add_argument('--headless', action='store_true', help='Offline PT check without viewer')
    parser.add_argument('--fast', action='store_true', help='Offline replay without frame pacing')
    parser.add_argument('--save-predictions', default=None, help='Optional new NPZ file, before display alignment')

    for action in parser._actions:
        if action.dest in ("model_size", "cano_ckpt", "lip_ckpt", "gp_ckpt"):
            action.help = "Unused in ONNX deployment; network identity is read from --onnx-dir/manifest.json"

    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if getattr(args, "headless", False) and (not OFFLINE_MODE or not OFFLINE_PT):
        parser.error('--headless requires offline PT input')

    return args


args = unity_args_setting()
device = inference_device(args)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
DENOISE_CKPT = args.cano_ckpt
LIP_CHECKPOINT_PATH = args.lip_ckpt
from stage_tran_gp.common import local_path
GP_CHECKPOINT = str(local_path(args.gp_ckpt))
OFFLINE_DIR = str(local_path(args.offline_dir))


def data_receive(data_getter, data_buffer, fps=40):
    from Aplus.tools.pd_controll import FpsController
    fc = FpsController(set_fps=fps)
    try:
        while RUNNING:
            fc.sleep()
            data = data_getter()
            data_buffer.extend(data)
    except Exception as e:
        print(str(e))
def compute_gyro_from_R(
    R_prev: torch.Tensor,
    R_cur: torch.Tensor,
    dt: float,
    angle_eps: float = 1e-4,
):
    """
    R_prev, R_cur: [N, 3, 3]
    return w: [N, 3] in rad/s
    """
    R_delta = R_prev.transpose(-1, -2).matmul(R_cur)
    aa = art.math.rotation_matrix_to_axis_angle(R_delta)
    if angle_eps > 0:
        aa = torch.where(aa.abs() < angle_eps, torch.zeros_like(aa), aa)
    w = aa / max(dt, 1e-6)
    w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    # if max(w.view(-1).cpu().numpy())>100:
    #     print(11)
    return w.clamp(-60.0, 60.0)


def project_to_so3(R: torch.Tensor) -> torch.Tensor:
    """
    Project a batch of 3x3 matrices to the nearest SO(3) via SVD.
    """
    orig_shape = R.shape
    R = R.reshape(-1, 3, 3).to(torch.float64)
    U, _, Vh = torch.linalg.svd(R)
    R_proj = U @ Vh
    det = torch.det(R_proj)
    mask = det < 0
    if mask.any():
        U_fix = U.clone()
        U_fix[mask, :, -1] *= -1
        R_proj = U_fix @ Vh
    return R_proj.to(torch.float32).reshape(orig_shape)


def load_flowdit(flow_ckpt_path: str, model_size: str = MODEL_SIZE) -> IMUCanonicalization:
    model = IMUCanonicalization(
            pretrained_ae=None,
            cin_state=9,
            cin_cond=9,
            cout=9,
            dropout=0.1,
            max_T=512,
            t_embed_dim=256,
            **get_cano_size_preset(model_size),
        ).to(device)

    state = torch.load(flow_ckpt_path, map_location="cpu")
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Canonicalization checkpoint {flow_ckpt_path!r} does not match model_size={model_size}. "
            "Select the matching --model-size and --cano-ckpt."
        ) from exc
    print(f"[IMU Denoise] model_size={model_size}, ckpt={flow_ckpt_path}")
    return model.to(device).eval()


@torch.no_grad()
def flow_sampler_euler(
    flow_model,
    x_noisy_9: torch.Tensor,
    vis_ids_full: torch.Tensor,
    mem_pad_mask: torch.Tensor = None,
    steps: int = 1,
    use_fp16: bool = False,
):
    """
    x_noisy_9: [1, L, K, 9] = [acc3, r6d6]
    return: [1, L, K, 9]
    """
    if getattr(flow_model, "latest_only", False):
        if steps != 1:
            raise ValueError("Latest-frame ONNX FGP requires exactly one Euler step")
        residual = flow_model(x_noisy_9, x_noisy_9, vis_ids_full, mem_pad_mask)
        return x_noisy_9[:, -1:] + residual
    x = x_noisy_9
    x_cond = x_noisy_9
    B = x.shape[0]

    for i in range(steps):
        t = torch.full((B,), i / max(steps, 1), device=x.device, dtype=x.dtype)
        dt = 1.0 / max(steps, 1)

        if use_fp16 and x.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                v = flow_model(
                    x_t_9=x,
                    x_n_9=x_cond,
                    vis_ids=vis_ids_full,
                    mem_pad_mask=mem_pad_mask,
                    # t=t,
                )
        else:
            v = flow_model(
                x_t_9=x,
                x_n_9=x_cond,
                vis_ids=vis_ids_full,
                mem_pad_mask=mem_pad_mask,
                # t=t,
            )

        x = x + dt * v
        # x  = v

    return x


class RealtimeIMUDenoiser:
    def __init__(
        self,
        ckpt_path: str,
        window_size: int = 30,
        chunk_size: int = 10,
        stride: int = 5,
        steps: int = 1,
        interval: int = 1,
        output_mode: str = "causal_ema",
        ema_alpha: float = 0.7,
        acc_scale: float = 30.0,
        use_fp16: bool = False,
        every_frame: bool = True,
        torch_compile: bool = False,
        model_size: str = MODEL_SIZE,
        onnx_model=None,
    ):
        self.ckpt_path = ckpt_path
        self.window_size = int(window_size)
        self.chunk_size = max(1, int(chunk_size))
        self.stride = max(1, int(stride))
        self.steps = int(steps)
        self.interval = max(1, int(interval))
        self.every_frame = bool(every_frame)
        self.output_mode = str(output_mode)
        self.ema_alpha = float(ema_alpha)
        self.acc_scale = float(acc_scale)
        self.use_fp16 = bool(use_fp16)
        self.K_out = 10
        self.model = onnx_model if onnx_model is not None else load_flowdit(ckpt_path, model_size=model_size)
        if getattr(self.model, "latest_only", False) and (not self.every_frame or self.steps != 1):
            raise ValueError("Latest-frame ONNX FGP requires every_frame=True and steps=1")
        if onnx_model is None and torch_compile and hasattr(torch, "compile") and device.type == "cuda":
            try:
                # default：编译较快；需要极限吞吐可改为 mode="max-autotune"（编译很久）
                self.model = torch.compile(self.model, mode="default")
                print("[IMU Denoise] torch.compile enabled (first frames may be slow)")
            except Exception as e:
                print(f"[IMU Denoise] torch.compile skipped: {e}")
        ws = self.window_size
        k = self.K_out
        self._x_noisy = torch.zeros(1, ws, k, 9, device=device, dtype=torch.float32)
        self._mem_pad_mask = torch.zeros(1, ws * k, dtype=torch.bool, device=device)
        self.vis_ids_full = torch.arange(self.K_out, dtype=torch.long, device=device).unsqueeze(0)
        self.reset()

    def reset(self):
        self.acc_buffer = deque(maxlen=self.window_size)
        self.rot_buffer = deque(maxlen=self.window_size)
        self.frame_count = 0
        self.last_chunk_frame = 0
        self.prev_out_acc = None
        self.prev_out_rot = None
        self.pending_outputs = deque()

    def _apply_causal_smoothing(self, acc: torch.Tensor, rot: torch.Tensor):
        if self.output_mode != "causal_ema" or self.prev_out_acc is None or self.prev_out_rot is None:
            self.prev_out_acc = acc
            self.prev_out_rot = rot
            return acc, rot

        alpha = min(max(self.ema_alpha, 0.0), 1.0)
        smoothed_acc = alpha * self.prev_out_acc + (1.0 - alpha) * acc
        smoothed_rot = alpha * self.prev_out_rot + (1.0 - alpha) * rot
        smoothed_rot = art.math.normalize_rotation_matrix(smoothed_rot)

        self.prev_out_acc = smoothed_acc
        self.prev_out_rot = smoothed_rot
        return smoothed_acc, smoothed_rot

    def _fill_model_input(self, acc_seq: torch.Tensor, rot_seq: torch.Tensor):
        """In-place pack [W,K,9] into self._x_noisy (avoids cat + unsqueeze alloc per step)."""
        ws = self.window_size
        r6d = art.math.rotation_matrix_to_r6d(rot_seq.reshape(-1, 3, 3)).reshape(ws, self.K_out, 6)
        self._x_noisy[0, :, :, :3].copy_(acc_seq / self.acc_scale)
        self._x_noisy[0, :, :, 3:9].copy_(r6d)

    @torch.inference_mode()
    def step(self, acc: torch.Tensor, rot: torch.Tensor):
        """
        acc: [10, 3]
        rot: [10, 3, 3]
        return denoised acc/rot for the latest frame
        """
        acc = acc.detach().to(device=device, dtype=torch.float32)
        rot = art.math.normalize_rotation_matrix(rot.detach().to(device=device, dtype=torch.float32))

        self.acc_buffer.append(acc)
        self.rot_buffer.append(rot)
        self.frame_count += 1

        if not self.every_frame:
            if self.pending_outputs:
                den_acc, den_rot = self.pending_outputs.popleft()
                return self._apply_causal_smoothing(den_acc, den_rot)

        if len(self.acc_buffer) < self.window_size:
            return acc, rot

        if not self.every_frame:
            if self.interval > 1 and self.frame_count % self.interval != 0:
                return acc, rot
            if self.frame_count - self.last_chunk_frame < self.stride:
                return acc, rot

        acc_seq = torch.stack(list(self.acc_buffer), dim=0)
        rot_seq = torch.stack(list(self.rot_buffer), dim=0)
        self._fill_model_input(acc_seq, rot_seq)

        clean_9 = flow_sampler_euler(
            flow_model=self.model,
            x_noisy_9=self._x_noisy,
            vis_ids_full=self.vis_ids_full,
            mem_pad_mask=self._mem_pad_mask,
            steps=self.steps,
            use_fp16=self.use_fp16,
        )[0]

        if self.every_frame:
            last = clean_9[-1]
            den_acc = last[:, :3] * self.acc_scale
            den_rot = art.math.r6d_to_rotation_matrix(last[:, 3:9].reshape(-1, 6)).reshape(
                self.K_out, 3, 3
            )
            return self._apply_causal_smoothing(den_acc, den_rot)

        tail_len = min(self.chunk_size, clean_9.shape[0])
        clean_tail = clean_9[-tail_len:]
        den_acc_tail = clean_tail[:, :, :3] * self.acc_scale
        den_rot_tail = art.math.r6d_to_rotation_matrix(clean_tail[:, :, 3:9].reshape(-1, 6)).reshape(
            tail_len, self.K_out, 3, 3
        )

        self.pending_outputs = deque(
            (den_acc_tail[i], den_rot_tail[i])
            for i in range(max(0, tail_len - self.stride), tail_len)
        )
        self.last_chunk_frame = self.frame_count

        if self.pending_outputs:
            den_acc, den_rot = self.pending_outputs.popleft()
            return self._apply_causal_smoothing(den_acc, den_rot)

        return acc, rot


def pose_mat_to_repr(pose_mat: torch.Tensor, rotation_type: str):
    """
    pose_mat: [24,3,3] torch
    return: 1D numpy array, compatible with preprocess()
    """
    pose_mat = pose_mat.float()

    if rotation_type == "DCM":
        return pose_mat.reshape(-1).cpu().numpy()              # 24*9
    elif rotation_type == "AXIS_ANGLE":
        aa = art.math.rotation_matrix_to_axis_angle(pose_mat)  # [24,3]
        return aa.reshape(-1).cpu()                # 24*3
    elif rotation_type == "QUATERNION":
        q = art.math.rotation_matrix_to_quaternion(pose_mat)   # [24,4] (wxyz)
        return q.reshape(-1).cpu().numpy()                     # 24*4
    elif rotation_type == "R6D":
        r6d = art.math.rotation_matrix_to_r6d(pose_mat)        # [24,6]
        return r6d.reshape(-1).cpu().numpy()                   # 24*6
    else:
        # 默认直接用 DCM（最安全）
        return pose_mat.reshape(-1).cpu().numpy()


def send_pose_to_unity(server, data, duplicate_second_actor: bool = False):
    if not duplicate_second_actor:
        server.update_data(data)
        return

    pose = preprocess(data, server.rotation_type)
    tran = server.get_trans()
    s = (
        ','.join(['%g' % v for v in pose]) + '#' +
        ','.join(['%g' % v for v in tran]) + '$' +
        ','.join(['%g' % v for v in pose]) + '#' +
        ','.join(['%g' % v for v in tran]) + '@'
    )
    server.conn.send(s.encode('utf8'))

def dynamic_calibration(t_gap=1):
    while True:
        time.sleep(1)
        if CALIBRATION_DONE:
            my_server.auto_calibrate()
            # break
        else:
            continue
w_ema = None
EMA = 0.85
USE_DYNAMIC_GYRO_DT = False
GYRO_ANGLE_EPS = 1e-4
imu_denoiser = None
FOOT_LOCK_ENABLED = False
FOOT_LOCK_BLEND = 0.75
FOOT_LOCK_VEL_THRESH = 0.045
FOOT_LOCK_HEIGHT_THRESH = 0.06
FOOT_GROUND_MARGIN = 0.01
foot_lock_state = None
lip_pose_predictor = None
smpl_body_model = None
gp_predictor = None
stage_tran_predictor = None
physics_optimizer = None


def pack_lip_imu_frame(acc: torch.Tensor, rot: torch.Tensor, imu_num=LIP_IMU_NUM, acc_scale=LIP_ACC_SCALE):
    """Match LIP offline eval: root-relative acc/rot, acc/scale, rot as r6d."""
    acc = acc.float().clamp(-60.0, 60.0)
    rot = art.math.normalize_rotation_matrix(rot.float())
    acc_rooted = torch.cat([acc[: imu_num - 1] - acc[imu_num - 1], acc[imu_num - 1 :]], dim=0)
    acc_rooted = acc_rooted @ rot[imu_num - 1]
    rot_rooted = torch.cat(
        [torch.matmul(rot[imu_num - 1].transpose(0, 1), rot[: imu_num - 1]), rot[imu_num - 1 :]],
        dim=0,
    )
    acc_feat = (acc_rooted / acc_scale).reshape(-1)
    rot_r6d = art.math.rotation_matrix_to_r6d(rot_rooted.reshape(-1, 3, 3)).reshape(imu_num, 6)
    return torch.cat([acc_feat, rot_r6d.reshape(-1)], dim=-1)


class RealtimeLIPPredictor:
    def __init__(self, model: BiPoser = None, imu_num=LIP_IMU_NUM, runner=None):
        self.model = model
        self.runner = runner
        self.imu_num = imu_num
        self.input_dim = imu_num * 9
        self.reset()

    def reset(self):
        self.h_s1 = None
        self.c_s1 = None
        self.h_s2 = None
        self.c_s2 = None
        if getattr(self, "runner", None) is not None:
            self.runner.reset()

    @torch.inference_mode()
    def step(self, acc: torch.Tensor, rot: torch.Tensor):
        x = pack_lip_imu_frame(acc, rot, imu_num=self.imu_num).view(1, 1, -1).to(device)
        if getattr(self, "runner", None) is None:
            from stage_tran.viewer.lip_pose import LipLSTMRunner
            self.runner = LipLSTMRunner(self.model)
        out_2 = self.runner.forward(x)
        pred_r6d = out_2.squeeze(0).squeeze(0).view(LIP_NUM_JOINTS, 6)
        pose_mat = art.math.r6d_to_rotation_matrix(pred_r6d)
        return pose_mat, torch.zeros(3, device=device)


def build_lip_model(imu_num=LIP_IMU_NUM):
    # This checkpoint was trained with Tanh; activations are absent from state_dict.
    model_s1 = EasyLSTM(
        n_input=imu_num * 9,
        n_hidden=256,
        n_output=LIP_NUM_JOINTS * 3,
        n_lstm_layer=2,
        bidirectional=False,
        output_type="seq",
        act_func="tanh",
        dropout=0.2,
    ).to(device)
    model_s2 = EasyLSTM(
        n_input=imu_num * 9 + LIP_NUM_JOINTS * 3,
        n_hidden=256,
        n_output=LIP_NUM_JOINTS * 6,
        n_lstm_layer=2,
        bidirectional=False,
        output_type="seq",
        act_func="tanh",
        dropout=0.2,
    ).to(device)
    return BiPoser(net_s1=model_s1, net_s2=model_s2, export_mode=True).to(device)


def reset_foot_lock_state():
    global foot_lock_state
    foot_lock_state = {
        "prev_global_feet": None,
        "locked_feet": None,
        "initialized": False,
    }


@torch.no_grad()
def stabilize_root_translation(pose_mat: torch.Tensor, tran: torch.Tensor):
    global foot_lock_state

    if foot_lock_state is None:
        reset_foot_lock_state()

    if smpl_body_model is None:
        return tran
    joint_pos = smpl_body_model.forward_kinematics(
        pose_mat.unsqueeze(0), tran=tran.unsqueeze(0)
    )[1][0].detach().cpu()
    foot_idx = torch.tensor([10, 11], dtype=torch.long)
    local_feet = joint_pos[foot_idx]
    tran = tran.detach().cpu().clone()
    global_feet = local_feet + tran.view(1, 3)

    # Keep the supporting foot close to the ground to reduce hovering.
    min_foot_y = float(global_feet[:, 1].min().item())
    if min_foot_y < FOOT_GROUND_MARGIN:
        tran[1] += FOOT_GROUND_MARGIN - min_foot_y
        global_feet[:, 1] += FOOT_GROUND_MARGIN - min_foot_y

    state = foot_lock_state
    if not state["initialized"]:
        state["prev_global_feet"] = global_feet.clone()
        state["locked_feet"] = global_feet.clone()
        state["initialized"] = True
        return tran

    prev_global_feet = state["prev_global_feet"]
    locked_feet = state["locked_feet"]
    foot_speed = torch.norm(global_feet - prev_global_feet, dim=1)
    foot_height = global_feet[:, 1]
    contact_mask = (foot_height < FOOT_LOCK_HEIGHT_THRESH) & (foot_speed < FOOT_LOCK_VEL_THRESH)

    if contact_mask.any():
        drift = global_feet[contact_mask][:, [0, 2]] - locked_feet[contact_mask][:, [0, 2]]
        drift_mean = drift.mean(dim=0)
        tran[[0, 2]] -= FOOT_LOCK_BLEND * drift_mean
        global_feet = local_feet + tran.view(1, 3)
        global_feet[:, 1] = torch.maximum(global_feet[:, 1], torch.full_like(global_feet[:, 1], FOOT_GROUND_MARGIN))

    locked_feet[contact_mask] = global_feet[contact_mask]
    locked_feet[~contact_mask] = global_feet[~contact_mask]
    state["prev_global_feet"] = global_feet.clone()
    state["locked_feet"] = locked_feet
    return tran


def align_comparison_translations(pred_tran, gt_tran, origins=None, root_height=None, gt_x_offset=1.5):
    """Align display origins once, retaining each trajectory's later motion."""
    pred = pred_tran.detach().cpu().float()
    truth = gt_tran.detach().cpu().float()
    if origins is None:
        origins = (pred.clone(), truth.clone())
    base = torch.zeros_like(pred)
    base[1] = origins[1][1] if root_height is None else root_height
    pred_display = pred - origins[0] + base
    gt_display = truth - origins[1] + base
    gt_display[0] += gt_x_offset
    return pred_display, gt_display, origins


def load_offline_pt_imu(folder):
    """Load calibrated world-frame IMU once, preserving frame and sensor order."""
    acc = torch.load(os.path.join(folder, "acc.pt"), map_location="cpu").float()
    rot = torch.load(os.path.join(folder, "rot.pt"), map_location="cpu").float()
    if acc.ndim == 4 and acc.shape[-1] == 1:
        acc = acc.squeeze(-1)
    if acc.ndim != 3 or acc.shape[-1] != 3 or acc.shape[1] not in (10, 11):
        raise ValueError(f"Expected acc [T,10/11,3] or [T,10/11,3,1], got {tuple(acc.shape)}")
    if rot.shape != (acc.shape[0], acc.shape[1], 3, 3):
        raise ValueError(f"IMU rotation shape/frame count mismatch: acc={tuple(acc.shape)}, rot={tuple(rot.shape)}")
    if len(acc) == 0:
        raise ValueError("Offline PT IMU sequence is empty")
    if acc.shape[1] == 11:
        # Match training caches: remove original slot 5, keep pelvis last.
        slots = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
        acc, rot = acc[:, slots], rot[:, slots]
    return acc.contiguous(), rot.contiguous()


def data_transmit(fps=30):
    global CALIBRATION_DONE
    global i_session
    global imu_order_clothes
    global imu_order_pant
    global R_prev_cache, last_time_cache
    global w_ema, imu_denoiser
    global lip_pose_predictor
    if gp_predictor is not None and fps != gp_predictor.config["fps"]:
        raise ValueError("Trained GP requires 30 Hz pose/IMU frames")
    if stage_tran_predictor is not None and fps != stage_tran_predictor.config["fps"]:
        raise ValueError("online_guarded requires 30 Hz pose/IMU frames")
    if physics_optimizer is not None and fps != physics_optimizer.settings.fps:
        raise ValueError("Physics optimizer FPS must match pose/IMU frames")
    fc = FpsController(set_fps=fps)
    from online_timing import FrameProfiler
    sync_cuda = PERF_PRINT_ENABLED and getattr(args, "perf_sync", False) and device.type == "cuda"
    perf = FrameProfiler(enabled=PERF_PRINT_ENABLED,
                         synchronize=(lambda: torch.cuda.synchronize(device)) if sync_cuda else None)
    def timed_pose(acc, rot):
        return perf.call("pose", lip_pose_predictor.step, acc, rot)
    from stage_tran_gp.outage import OutageGate, spans, unmeasured_frames
    outage_gate = OutageGate()
    pt_unmeasured = None
    live_latest = (None, None)

    def refill_hold():
        """Held output while FGP refills after a restart; None before the first result."""
        if gp_predictor is not None and gp_predictor.last_result is not None:
            return gp_predictor.hold(long_outage=True)
        return None

    use_offline_pt = OFFLINE_MODE and OFFLINE_PT
    if use_offline_pt and imu_denoiser is None:
        raise RuntimeError("OFFLINE_PT requires FGP: enable DENOISE_ENABLED and provide DENOISE_CKPT")
    # 如果使用离线文件，先读取全部行，否则等待传感器数据
    gt_pose = None
    gt_tran = None
    gt_eval_acc = None
    gt_eval_rot = None
    gt_frame_idx = 0
    if OFFLINE_MODE:
        if use_offline_pt:
            acc_pt_data, rot_pt_data = load_offline_pt_imu(OFFLINE_DIR)
            if getattr(args, "max_frames", None) is not None:
                acc_pt_data, rot_pt_data = acc_pt_data[:args.max_frames], rot_pt_data[:args.max_frames]
            print(f"[Offline PT] acc.pt/rot.pt: T={len(acc_pt_data)}, 10 IMU -> FGP -> LIP")
        else:
            offline_path = os.path.join(OFFLINE_DIR, "sensor_data.txt")
            print(f"使用离线 txt 数据文件: {offline_path}")
            if not os.path.exists(offline_path):
                raise FileNotFoundError(f"离线数据文件不存在: {offline_path}")
            with open(offline_path, 'r', encoding='ascii') as f:
                offline_lines = f.readlines()
            if len(offline_lines) < 1:
                raise ValueError("离线数据文件为空")
            line_idx = 0
        if GT_COMPARE_ENABLED:
            gt_pose_path = os.path.join(OFFLINE_DIR, "pose.pt")
            gt_tran_path = os.path.join(OFFLINE_DIR, "tran.pt")
            if not os.path.exists(gt_pose_path) or not os.path.exists(gt_tran_path):
                raise FileNotFoundError(f"GT 文件不存在: {gt_pose_path} / {gt_tran_path}")
            gt_pose = torch.load(gt_pose_path, map_location="cpu").float()
            gt_tran = torch.load(gt_tran_path, map_location="cpu").float()
            if use_offline_pt:
                n = min(len(acc_pt_data), len(gt_pose), len(gt_tran))
                if n == 0:
                    raise ValueError("No aligned PT/GT frames")
                acc_pt_data, rot_pt_data = acc_pt_data[:n], rot_pt_data[:n]
                gt_pose, gt_tran = gt_pose[:n], gt_tran[:n]
                print(f"[GT] raw PT frame i -> pose/tran frame i, T={n}; FGP warmup keeps original frame indices")
            else:
                # 与 LIP evaluation_10.py 同一套输入：去噪 IMU 和 pose.pt 等长、逐帧对齐。
                eval_imu_pairs = (
                    ("acc_denoised_10_U100hL7.07h_residual.pt", "rot_denoised_10_U100hL7.07h_residual.pt"),
                    ("acc.pt", "rot.pt"),
                )
                for acc_name, rot_name in eval_imu_pairs:
                    acc_path = os.path.join(OFFLINE_DIR, acc_name)
                    rot_path = os.path.join(OFFLINE_DIR, rot_name)
                    if os.path.exists(acc_path) and os.path.exists(rot_path):
                        gt_eval_acc = torch.load(acc_path, map_location="cpu").float().squeeze(-1)
                        gt_eval_rot = torch.load(rot_path, map_location="cpu").float()
                        if gt_eval_acc.shape[1] == 11:
                            gt_eval_acc = torch.cat([gt_eval_acc[:, :5], gt_eval_acc[:, 6:]], dim=1)
                            gt_eval_rot = torch.cat([gt_eval_rot[:, :5], gt_eval_rot[:, 6:]], dim=1)
                        n = min(gt_eval_acc.shape[0], gt_eval_rot.shape[0], gt_pose.shape[0], gt_tran.shape[0])
                        gt_eval_acc = gt_eval_acc[:n]
                        gt_eval_rot = gt_eval_rot[:n]
                        gt_pose = gt_pose[:n]
                        gt_tran = gt_tran[:n]
                        print(
                            f"[GT] 按评测对齐: {acc_name} 第 i 帧 -> pose/tran 第 i 帧, "
                            f"T={n}, sensor_txt={len(offline_lines)} 不参与对齐"
                        )
                        print("[GT] compare_global: 画面中是预测，左侧是 GT")
                        break
                if gt_eval_acc is None:
                    raise FileNotFoundError(f"找不到和 pose.pt 对齐的 IMU: {OFFLINE_DIR}")
        if use_offline_pt:
            pt_unmeasured = unmeasured_frames(acc_pt_data.numpy(), rot_pt_data.numpy())
            gaps = spans(pt_unmeasured)
            print(f"[Offline PT] 断流插值帧: {len(gaps)} 段, 共 {pt_unmeasured.sum() / fps:.1f} s; 这些帧冻结输出, 恢复后重启跟踪")
            for first, end in gaps:
                print(f"    {first / fps:7.2f} s -> {end / fps:7.2f} s ({(end - first) / fps:.2f} s)")
        print('[Offline] PT 已加载，直接回放，无需硬件校准' if use_offline_pt else '已加载离线数据，准备校准')
    else:
        # 等待数据接收
        while RUNNING:
            time.sleep(2)
            # print('已接收衣服数据app:', len(receive_bleak_085.data_up_buffer))
            # print('已接收裤子数据app:', len(receive_bleak_085.data_down_buffer))
            if len(receive_085_COM.data_up_buffer) < 2:
                print('\r', '等待接收衣服数据...', end='')
                continue
            if len(receive_085_COM.data_down_buffer) < 2:
                print('\r', '等待接收裤子数据...', end='')
                continue
            else:
                break
        input('数据接收成功, 接下来进行校准数据采集, 请输入任意字符开始')
    # 校准前倒计时3秒
    # for i in range(3):
    #     time.sleep(1)
    #     print(3 - i)
    frame_idx_pt = 0
    tran0 = None
    compare_origins = None
    gp_status = None
    while RUNNING:
        # time.sleep(1 / fps)
        if not getattr(args, "fast", False):
            fc.sleep()
        

        if CALIBRATION_DONE == False:
            if use_offline_pt:
                print("[Offline PT] 使用已转换到训练坐标系的 IMU，跳过 TXT/T-pose 校准")
                # TXT/live calibration starts Unity inside set_calibrate_data().
                # PT bypasses that method, so start and accept Unity explicitly
                # before consuming the first IMU frame.
                my_server.unity_start(run_unity_package=my_server.run_unity_package)
            else:
                # input('接下来请按任意键开始姿态校准')
                print('请保持站立')
                for i in range(5):
                    time.sleep(1)
                    print(3 - i)

                print('校准数据采集完成!上传中...')
                # 读取数据 重新排序 拼接（仅支持 txt 离线）
                if OFFLINE_MODE:
                    # 离线 txt 每行格式: timestamp, accs(N*3), oris(N*9)
                    # 取前60帧平均作为t-pose
                    recent_lines = offline_lines[:60]
                    vals = []
                    for ln in recent_lines:
                        parts = ln.strip().split(',')
                        if len(parts) < 2:
                            continue
                        nums = [float(x) for x in parts[1:] if x != '']
                        vals.append(nums)
                    arr = np.array(vals)  # [M, N*12]
                    N = 11
                    acc_all = arr[:, : N * 3].reshape(-1, N, 3)[:, [0,1,2,3,4,6,7,8,9,10],:]  # [M,N,3]
                    oris_all = arr[:, N * 3: N * 3 + N * 9].reshape(-1, N, 3, 3)[:, [0,1,2,3,4,6,7,8,9,10],:]  # [M,N,3,3]
                    tpose_acc = torch.FloatTensor(acc_all.mean(axis=0))  # [N,3]
                    tpose_oris = torch.FloatTensor(oris_all.mean(axis=0))  # [N,3,3]
                    tpose_acc = tpose_acc.reshape(-1)
                    tpose_oris = tpose_oris.reshape(-1)
                    tpose_data = np.array(torch.cat([tpose_acc, tpose_oris], dim=0)).tolist()
                else:
                    tpose_data_clothes = np.array(receive_085_COM.data_up_buffer)[-60:].reshape(-1, 6, 7)[:, imu_order_clothes,
                                         :].mean(axis=0)
                    tpose_data_pant = np.array(receive_085_COM.data_down_buffer)[-60:].reshape(-1, 5, 7)[:, imu_order_pant,
                                      :].mean(axis=0)
                    tpose_data = np.concatenate([tpose_data_clothes, tpose_data_pant], axis=0)
                    # print(tpose_data.shape)
                    tpose_acc = torch.FloatTensor(tpose_data[:, 0:3])
                    tpose_q = torch.FloatTensor(tpose_data[:, 3:7])
                    tpose_oris = quaternion_to_rotation_matrix(tpose_q)

                    tpose_acc = tpose_acc.reshape(-1)
                    tpose_oris = tpose_oris.reshape(-1)

                    tpose_data = np.array(torch.cat([tpose_acc, tpose_oris], dim=0)).tolist()

                # ------------添加calibration数据传输代码-------------
                print('校准数据设置中')
                # my_server.set_calibrate_data(tpose_data)
                print(len(tpose_data))
                my_server.set_calibrate_data(tpose_data)
                torch.save(
                    {
                        "tpose_acc": tpose_acc.cpu(),      # [N,3]
                        "tpose_oris": tpose_oris.cpu(),    # [N,3,3]
                    },
                    os.path.join(output_dir, "tpose_data.pt"),
                )
                torch.save(my_server.smpl2imu, os.path.join(output_dir, "smpl2imu.pt"))
                torch.save(my_server.device2bone, os.path.join(output_dir, "device2bone.pt"))
                print('保存calibration参数')

            # -------------------------------------------------
            CALIBRATION_DONE = True
            record_begin_t = time.time()
            if lip_pose_predictor is not None:
                lip_pose_predictor.reset()
            if gp_predictor is not None:
                gp_predictor.reset()
            if stage_tran_predictor is not None:
                stage_tran_predictor.reset()
            if physics_optimizer is not None:
                physics_optimizer.reset()
            gp_status = None
            tran0 = None
            compare_origins = None
            outage_gate.reset()
            reset_foot_lock_state()
            R_prev_cache = None
            last_time_cache = None
            w_ema = None
            perf.reset()
            if imu_denoiser is not None:
                imu_denoiser.reset()
            print("[LIP] LSTM state reset.")
            # 开始上传实时数据
        else:
            if use_offline_pt:
                if frame_idx_pt >= len(acc_pt_data):
                    if getattr(args, "headless", False):
                        my_server.finish()
                    print("\n已到达离线 PT 数据末尾，停止回放")
                    return
                acc = acc_pt_data[frame_idx_pt]
                rot = rot_pt_data[frame_idx_pt]
                imu_missing = bool(pt_unmeasured[frame_idx_pt])
                frame_idx_pt += 1
                data = []
            elif OFFLINE_MODE and gt_eval_acc is not None:
                # 推理和 GT 都走评测序列，不再用 sensor_data.txt 的行号。
                imu_missing = False
                data = []
            elif OFFLINE_MODE:
                imu_missing = False
                # 从离线 txt 读取每行数据
                if line_idx >= len(offline_lines):
                    print('\n已到达离线数据末尾，停止运行')
                    return
                parts = offline_lines[line_idx].strip().split(',')
                nums = [float(x) for x in parts[1:] if x != '']
                data = nums  # accs + oris flattened
                line_idx += 1

            else:
                now_t = time.time()
                # Each received packet is a new array; the same object means no new data this tick.
                latest = (receive_085_COM.data_up_buffer[-1], receive_085_COM.data_down_buffer[-1])
                imu_missing = latest[0] is live_latest[0] or latest[1] is live_latest[1]
                live_latest = latest
                data_clothes = latest[0].reshape(6, 7)[imu_order_clothes]
                data_pant = latest[1].reshape(5, 7)[imu_order_pant]
                data = np.concatenate([data_clothes, data_pant], axis=0)
                # for i, row in enumerate(data):
                #     print(f'Sensor {i + 1}: ' + ' | '.join(f'{x:.4f}' for x in row))
                accs = torch.FloatTensor(data[:, 0:3])
                q = torch.FloatTensor(data[:, 3:7])
                oris = quaternion_to_rotation_matrix(q)

                # print(oris[:4])
                # print('++++++++++++++')
                # print(q)
                accs = accs.view(-1)
                oris = oris.view(-1)

                data = np.array(torch.cat([accs, oris], dim=0)).tolist()
                last_time_cache = now_t

            latest_time = get_time_stamp()
            sensor_data = latest_time + ','
            for d in data:
                sensor_data += str(d) + ','
            sensor_data = sensor_data[:-1]
            sensor_data += '\n'

            # txt_file_sensor.write(sensor_data)
            # txt_file_sensor.flush()

            # -------------------------
            # LIP 推理缓存
            # -------------------------
            # R_prev_cache = None
            # last_time_cache = None

            # ------------添加数据实时传输代码-------------
            if ShowRealtimePose:
                perf.begin_frame()

                # ===========================
                # LIP realtime inference
                # ===========================
                if "R_prev_cache" not in globals():
                    R_prev_cache = None
                    last_time_cache = None



                # 断流帧不送入 FGP/LIP，显示冻结在最后结果；长断流恢复后重置并重启跟踪。
                held_result = None
                if imu_missing:
                    outage_gate.mark_missing()
                    if gp_predictor is not None:
                        held_result = gp_predictor.hold(outage_gate.long_outage)
                        if held_result is None:
                            continue
                    else:
                        continue
                elif outage_gate.mark_measured():
                    if imu_denoiser is not None:
                        imu_denoiser.reset()
                    if lip_pose_predictor is not None:
                        lip_pose_predictor.reset()
                    if gp_predictor is None:
                        if stage_tran_predictor is not None:
                            stage_tran_predictor.reset()
                        if physics_optimizer is not None:
                            physics_optimizer.reset()
                    print("\n[Outage] IMU 恢复: 已重置 FGP/LIP; FGP 窗口补满、预热后从当前姿态重启跟踪")

                # 对输入数据执行校准（离线 txt 与在线均需校准）

                if held_result is not None:
                    pass
                elif use_offline_pt:
                    acc = acc.to(device=device, dtype=torch.float32).view(10, 3).clamp(-60.0, 60.0)
                    rot = rot.to(device=device, dtype=torch.float32).view(10, 3, 3)
                    acc, rot = perf.call("cano", imu_denoiser.step, acc, rot)
                    if len(imu_denoiser.acc_buffer) < imu_denoiser.window_size:
                        held_result = refill_hold()
                        if held_result is None:
                            continue
                    acc_pose, rot_pose = acc.view(10, 3), rot.view(10, 3, 3)
                elif gt_eval_acc is not None:
                    if gt_frame_idx >= gt_eval_acc.shape[0]:
                        print("\n已到达评测序列末尾，停止运行")
                        return
                    acc_pose = gt_eval_acc[gt_frame_idx].to(device=device, dtype=torch.float32).view(10, 3)
                    rot_pose = gt_eval_rot[gt_frame_idx].to(device=device, dtype=torch.float32).view(10, 3, 3)
                    gt_frame_idx += 1
                else:
                    # 你的 reorder 逻辑保留
                    if len(data)==132:
                        data0 = np.concatenate([data[:5*3], data[6*3:11*3],
                                            data[11*3:11*3+5*9], data[11*3+6*9:]], axis=0)
                    else:
                        data0 = data
                    data = my_server.calibrate(data0, acc_scale = 30)
                    data_auto = my_server.calibrate_auto(data0, acc_scale = 30)

                    acc = torch.tensor(data[:10*3], dtype=torch.float32, device=device).view(10, 3)*30
                    rot = torch.tensor(data[10*3:], dtype=torch.float32, device=device).view(10, 3, 3)
                    # rot = art.math.normalize_rotation_matrix(rot)
                    # if max(acc.view(-1).cpu().numpy())>50:
                    #     print(11)
                    if imu_denoiser is not None:
                        acc, rot = perf.call("cano", imu_denoiser.step, acc, rot)
                        if len(imu_denoiser.acc_buffer) < imu_denoiser.window_size:
                            held_result = refill_hold()
                            if held_result is None:
                                continue

                    acc_pose = acc.view(10, 3)
                    rot_pose = rot.view(10, 3, 3)

                if lip_pose_predictor is None:
                    continue

                if gp_predictor is not None:
                    # Joint cost of the GP head, velocity fusion and native physics.
                    with perf.measure("physics"):
                        if held_result is not None:
                            stage_result = held_result
                        else:
                            from stage_tran.pose_packet_guard import invalid_imu_packets
                            packet_invalid = bool(invalid_imu_packets(
                                acc_pose.detach().cpu()[None], rot_pose.detach().cpu()[None],
                            )[0])
                            # 跟踪从有效包开始；跳过无效帧时保留原始 GT 帧号。
                            if packet_invalid and gp_predictor.pose_guard.previous is None:
                                skipped = frame_idx_pt - 1 if use_offline_pt else (gt_frame_idx - 1 if gt_eval_acc is not None else -1)
                                print(f"[GT] 跳过无效 IMU 帧 {skipped}，等第一帧有效数据再对齐")
                                continue
                            stage_result = gp_predictor.step_with_pose_predictor(
                                timed_pose, acc_pose, rot_pose,
                            )
                        pose_mat = stage_result["pose"]
                        tran = stage_result["translation"]
                        source_id = frame_idx_pt - 1 if use_offline_pt else (gt_frame_idx - 1 if gt_eval_acc is not None else -1)
                        gp_predictor.record_frame(stage_result, source_id)
                        status = stage_result["diagnostics"]["status"]
                        if status != gp_status:
                            print(f"\n[GP trained] {status}")
                            gp_status = status
                elif stage_tran_predictor is not None:
                    with perf.measure("tran"):
                        from stage_tran.pose_packet_guard import invalid_imu_packets
                        packet_invalid = bool(invalid_imu_packets(
                            acc_pose.detach().cpu()[None], rot_pose.detach().cpu()[None],
                        )[0])
                        if packet_invalid and stage_tran_predictor.pose_guard.previous is None:
                            skipped = frame_idx_pt - 1 if use_offline_pt else (gt_frame_idx - 1 if gt_eval_acc is not None else -1)
                            print(f"[GT] 跳过无效 IMU 帧 {skipped}，等第一帧有效数据再对齐")
                            continue
                        stage_result = stage_tran_predictor.step_with_pose_predictor(
                            timed_pose, acc_pose, rot_pose,
                        )
                        pose_mat = stage_result["pose"]
                        tran = stage_result["translation"]
                        status = stage_result["diagnostics"]["status"]
                        if status != gp_status:
                            print(f"\n[StageTran online_guarded] {status}")
                            gp_status = status
                else:
                    pose_mat, tran = timed_pose(acc_pose, rot_pose)
                with perf.measure("transfer"):
                    pose_mat = pose_mat.detach().cpu()
                    tran = tran.detach().cpu()
                if physics_optimizer is not None:
                    previous_failures = physics_optimizer.failures
                    pose_mat, tran, physics_info = perf.call("physics", physics_optimizer.update, pose_mat, tran)
                    if physics_info["qp_failures"] > previous_failures:
                        print("\n[Physics] QP failed; optimizer reset to current prediction")
                if tran0 is None:
                    tran0 = tran
                # pose_mat = pose_mat.detach().cpu()
                # pose_aa = art.math.rotation_matrix_to_axis_angle(pose_mat)
                # ✅ 把 pose_mat 转成 preprocess能吃的格式
                perf.start("view")
                if getattr(args, "headless", False):
                    display_pose = pose_mat
                    if gp_predictor is None and stage_tran_predictor is None and physics_optimizer is None:
                        display_pose = pose_mat.clone()
                        display_pose[[12, 15]] = torch.eye(3, dtype=pose_mat.dtype)
                else:
                    pose_repr = pose_mat_to_repr(pose_mat, my_server.rotation_type)
                    if gp_predictor is None and stage_tran_predictor is None and physics_optimizer is None:
                        pose_repr[45:48] = torch.tensor([0, 0, 0])
                        pose_repr[36:39] = torch.tensor([0, 0, 0])

                # my_server.operator(data_auto)
                # data_feed = my_server.to_predict_data()
                # result = i_session.run(output_names=None, input_feed=data_feed)
                # pose_baselne = my_server.predict_result(result)

                # Send the result to Unity or validate it in the headless sink.
                try:
                    if hasattr(my_server, 'conn') and my_server.conn is not None:
                        if FOOT_LOCK_ENABLED and gp_predictor is None and stage_tran_predictor is None and physics_optimizer is None:
                            tran = stabilize_root_translation(pose_mat, tran)
                        if OFFLINE_MODE and GT_COMPARE_ENABLED and gt_pose is not None:
                            gt_idx = (frame_idx_pt - 1) if use_offline_pt else ((gt_frame_idx - 1) if gt_eval_acc is not None else (line_idx - 1))
                            if gt_idx < 0 or gt_idx >= gt_pose.shape[0] or gt_idx >= gt_tran.shape[0]:
                                print('\n已到达 GT 末尾，停止运行')
                                return
                            if getattr(args, "headless", False):
                                gt_matrix = art.math.axis_angle_to_rotation_matrix(gt_pose[gt_idx].reshape(24, 3))
                            else:
                                gt_pose_repr = gt_pose[gt_idx].reshape(-1).to(dtype=pose_repr.dtype)
                            display_tran, gt_display_tran, compare_origins = align_comparison_translations(
                                tran, gt_tran[gt_idx], compare_origins,
                                root_height=COMPARE_ROOT_HEIGHT,
                                gt_x_offset=(0.0 if getattr(args, "headless", False) else COMPARE_GT_X_OFFSET),
                            )
                            if getattr(args, "headless", False):
                                my_server.update_matrices(display_pose, display_tran, gt_matrix, gt_display_tran)
                            else:
                                my_server.update_data_compare_global(
                                    pose_repr, display_tran, gt_pose_repr, gt_display_tran
                                )
                        elif args.mode in ('single_global', 'single_global_michelle', 'single_global_ybot'):
                            display_tran = tran.clone()
                            if gp_predictor is not None or stage_tran_predictor is not None or physics_optimizer is not None:
                                display_tran += display_tran.new_tensor(STAGE_TRAN_UNITY_OFFSET)
                            else:
                                display_tran[2] *= 0.7
                                display_tran[1] += 1
                            if getattr(args, "headless", False):
                                my_server.update_matrices(display_pose, display_tran)
                            else:
                                my_server.update_data_global(pose_repr, display_tran)
                        elif args.mode == 'single_local':
                            local_tran = torch.zeros(3, dtype=pose_mat.dtype)
                            if getattr(args, "headless", False):
                                local_tran[1] = 1.0
                                my_server.update_matrices(display_pose, local_tran)
                            else:
                                my_server.update_data_twins(pose_repr, local_tran, pose_repr, local_tran)
                        # elif args.mode == 'twins':
                        #     tran = torch.tensor([0,0,0],dtype=pose_repr.dtype)
                        #     my_server.update_data_twins(pose_repr, tran, pose_baselne ,tran)
                            
                        perf.stop("view")
                        timing = perf.commit(gp_status or "tracking")
                        if timing is not None:
                            print("\r" + perf.format(timing), end='', flush=True)
                    else:
                        pass
                except Exception as e:
                    if not RUNNING:
                        return
                    if getattr(args, "headless", False):
                        raise
                    print(f"update_data 发生错误: {e}")
            # -----------------------------------------
            
            



def run_transmission_until_stopped(transmit, server, port_manager=None):
    """Keep SIGINT handling on the main thread and release blocked socket sends."""
    import socket as socket_module
    from threading import Thread as WorkerThread
    import time as shutdown_time

    global RUNNING
    errors = []
    def guarded_transmit():
        try:
            transmit()
        except BaseException as error:
            errors.append(error)
    worker = WorkerThread(target=guarded_transmit, name="FGP-LIP-GP-transmit", daemon=True)
    try:
        if not getattr(args, "headless", False) and getattr(server, "conn", None) is not None:
            server.conn.settimeout(1.0)
        worker.start()
        # Do not wait indefinitely in Thread.join() on Windows. Short sleeps let
        # the main thread dispatch Ctrl+C while inference runs in the worker.
        while worker.is_alive():
            shutdown_time.sleep(.1)
    except KeyboardInterrupt:
        print("\n[Stop] 收到 Ctrl+C，正在停止推理并关闭连接…", flush=True)
    finally:
        RUNNING = False
        if getattr(args, "headless", False):
            server.close()
        else:
            conn = getattr(server, "conn", None)
            if conn is not None:
                try:
                    conn.shutdown(socket_module.SHUT_RDWR)
                except OSError:
                    pass
                finally:
                    conn.close()
        if port_manager is not None:
            # MultiPortManager stores (serial_port, receive_buffer) pairs.
            for serial_port, _ in port_manager.active_ports.values():
                try:
                    serial_port.close()
                except Exception as error:
                    print(f"[Stop] 关闭串口失败: {error}", flush=True)
        if worker.ident is not None:
            worker.join(timeout=2.0)
        # A worker stuck in a native call cannot hold Python open indefinitely.
        # Do not claim inference has completed if the daemon has not returned.
        if worker.is_alive():
            print("[Stop] 推理调用尚未返回，退出主程序。", flush=True)
        if gp_predictor is not None:
            gp_predictor.close()
    if errors:
        raise RuntimeError('debug inference failed') from errors[0]


def resolve_visualization_mode(requested, offline, compare_enabled):
    if requested in ('single_global', 'single_global_michelle', 'single_global_ybot'):
        return requested, False
    if requested == 'compare_global':
        if not offline:
            raise ValueError("compare_global requires offline GT data")
        return 'compare_global', True
    return ('compare_global', True) if offline and compare_enabled else ('single_global', False)


if __name__ == "__main__":
    output_dir = data_save_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir.mkdir(parents=True, exist_ok=False)

    args.mode, GT_COMPARE_ENABLED = resolve_visualization_mode(
        args.mode, OFFLINE_MODE, GT_COMPARE_ENABLED,
    )

    if args.mode in ('single_global_michelle', 'single_global_ybot'):
        args.visualizer = 'unity'

    if OFFLINE_MODE and OFFLINE_PT:
        if not DENOISE_ENABLED or (args.backend != "onnx" and not os.path.isfile(DENOISE_CKPT)):
            raise RuntimeError("OFFLINE_PT requires DENOISE_ENABLED=True and a valid DENOISE_CKPT")
        if GT_COMPARE_ENABLED and not all(os.path.isfile(os.path.join(OFFLINE_DIR, name)) for name in ("pose.pt", "tran.pt")):
            GT_COMPARE_ENABLED = False
            print("[Offline PT] 未找到完整 pose.pt/tran.pt，关闭 GT 对比，仅显示预测")

    # 离线 GT 对比使用 compare_global；在线仍用 single_global
    if OFFLINE_MODE and GT_COMPARE_ENABLED:
        args.mode = 'compare_global'
    elif args.mode not in ('single_global_michelle', 'single_global_ybot'):
        args.mode = 'single_global'
    
    
    lip_ckpt = os.path.abspath(LIP_CHECKPOINT_PATH)
    if args.backend != "onnx" and not os.path.exists(lip_ckpt):
        raise FileNotFoundError(f"LIP checkpoint not found: {lip_ckpt}")

    from stage_tran.runtime import configure_runtime
    configure_runtime(args, device)
    onnx_bundle = OnnxBundle(args.onnx_dir, threads=args.onnx_threads) if args.backend == "onnx" else None
    if onnx_bundle:
        args.model_size = onnx_bundle.model_size
        lip_pose_predictor = RealtimeLIPPredictor(runner=onnx_bundle.lip_runner())
    else:
        lip_net = build_lip_model(LIP_IMU_NUM)
        state = torch.load(lip_ckpt, map_location="cpu")
        lip_net.load_state_dict(state.get("model", state))
        lip_net.eval()
        lip_pose_predictor = RealtimeLIPPredictor(lip_net, imu_num=LIP_IMU_NUM)
    print(f"[Debug] backend={args.backend}, device={device}, translation={args.translation_mode}", flush=True)
    if args.translation_mode == "gp":
        from stage_tran_gp.debug_adapter import DebugGPAdapter
        gp_predictor = DebugGPAdapter(
            SMPL_MODEL_FILE, GP_CHECKPOINT, cano_checkpoint=DENOISE_CKPT,
            lip_checkpoint=LIP_CHECKPOINT_PATH,
            save_predictions=args.save_predictions,
            upstream_hashes=onnx_bundle.checkpoint_hashes if onnx_bundle else None,
            network=OnnxGPNetwork(args.gp_onnx_dir or args.onnx_dir, threads=args.gp_onnx_threads) if onnx_bundle else None,
        )
        atexit.register(gp_predictor.close)
        smpl_body_model = None
    else:
        from stage_tran import OnlineGuarded
        from stage_tran.physics_optimizer import GlobalPosePhysicsOptimizer, PhysicsSettings
        stage_tran_predictor = OnlineGuarded(
            SMPL_MODEL_FILE, assume_flat_floor=True, device=device,
        )
        if onnx_bundle:
            onnx_bundle.configure_stage_tran(stage_tran_predictor, threads=args.stage_tran_onnx_threads)
        physics_optimizer = GlobalPosePhysicsOptimizer(
            SMPL_MODEL_FILE, settings=PhysicsSettings(fps=30.0),
        )
        smpl_path = os.path.abspath(SMPL_MODEL_FILE)
        smpl_body_model = art.ParametricModel(smpl_path, device=device) if os.path.exists(smpl_path) else None
        print("[StageTran] online_guarded + physics optimizer", flush=True)
    print(f"[LIP] loaded ONNX bundle: {args.onnx_dir}" if onnx_bundle else f"[LIP] loaded checkpoint: {lip_ckpt}")

    device_config_clothes = config.device_config.jacket_6IMU
    imu_order_clothes = device_config_clothes['imu_order']

    device_config_pant = config.device_config.pants_5IMU
    imu_order_pant = device_config_pant['imu_order']
    beta = [1.23633747e+00, -7.79002046e-02, 1.39674025e-01, -6.36826841e-01,
            -1.84661462e-01, 7.05933973e-01, 6.46934647e-02, 1.38463431e-01,
            -6.61722247e-02, 2.84141800e-05]
    if getattr(args, "headless", False):
        from stage_tran_gp.debug_adapter import HeadlessDebugViewer
        my_server = HeadlessDebugViewer()
    else:
        my_server = DataProcessServer_FullBody(rotation_type=args.rotation_type, part=args.part,
                                               config=[device_config_clothes, device_config_pant], mode=demo_mode.FULL,
                                               track_trans=True,
                                               calibration_session=None, run_unity_package=True,
                                               physics_optim=False,
                                               cali_pose='T', beta=beta,unity_mode=args.mode)

    if DENOISE_ENABLED:
        if onnx_bundle is not None or os.path.exists(DENOISE_CKPT):
            imu_denoiser = RealtimeIMUDenoiser(
                ckpt_path=DENOISE_CKPT,
                model_size=args.model_size,
                window_size=DENOISE_WINDOW_SIZE,
                chunk_size=DENOISE_CHUNK_SIZE,
                stride=DENOISE_STRIDE,
                steps=DENOISE_STEPS,
                interval=DENOISE_INTERVAL,
                output_mode=DENOISE_OUTPUT_MODE,
                ema_alpha=DENOISE_EMA_ALPHA,
                acc_scale=DENOISE_ACC_SCALE,
                use_fp16=(device.type == "cuda"),
                every_frame=DENOISE_EVERY_FRAME,
                torch_compile=DENOISE_TORCH_COMPILE,
                onnx_model=onnx_bundle.flow_model() if onnx_bundle else None,
            )
            print(
                f"[IMU Denoise] enabled, window={DENOISE_WINDOW_SIZE}, "
                f"every_frame={DENOISE_EVERY_FRAME}, torch_compile={DENOISE_TORCH_COMPILE}, "
                f"chunk={DENOISE_CHUNK_SIZE}, stride={DENOISE_STRIDE}, "
                f"steps={DENOISE_STEPS}, interval={DENOISE_INTERVAL}, "
                f"mode={DENOISE_OUTPUT_MODE}, ema={DENOISE_EMA_ALPHA}, model_source={args.onnx_dir if onnx_bundle else DENOISE_CKPT}"
            )
        else:
            print(f"[IMU Denoise] checkpoint not found, skip denoise: {DENOISE_CKPT}")
            imu_denoiser = None

    clock = Clock()


    manager = None
    # 连接传感器

    if not OFFLINE_MODE:
        manager = MultiPortManager()
        manager.connect_devices()
        start_data_threads(manager, receive_085_COM.data_up_buffer, receive_085_COM.data_down_buffer)
    def transmit_with_viewer_status():
        try:
            data_transmit(fps=args.fps)
        except Exception as error:
            if not RUNNING:
                return
            if getattr(args, "headless", False):
                my_server.finish(error=str(error))
            raise
        else:
            if getattr(args, "headless", False):
                my_server.finish()

        finally:
            if gp_predictor is not None:
                gp_predictor.close()

    run_transmission_until_stopped(
        transmit_with_viewer_status, my_server, manager,
    )
