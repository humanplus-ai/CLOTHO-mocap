"""ONNX CPU version of live garment IMU -> FGP -> LIP visualization.

Receiver: ble_uart_two_update UB/CRC/UTC protocol; legacy receivers remain optional.
Run from FGP/: python "online_fgp+LIP_realtime_onnx.py" --port COM6
"""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import socket
import sys
import time

sys.coinit_flags = 0
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import articulate as art
from Aplus.models import EasyLSTM
from PoseReconstruction.LIP_model import BiPoser
from cano_model_config import CANO_SIZE_PRESETS, get_cano_size_preset
from neural_backbone import IMUCanonicalization
from hardware_boot import receive_085_COM as receiver
from online_timing import FrameProfiler
from onnx_inference import add_inference_arguments, inference_device, OnnxBundle
from stage_tran_gp.onnx_network import OnnxGPNetwork
from stage_tran_gp.outage import OutageGate, RESTART_WARMUP_FRAMES

ROOT = Path(__file__).resolve().parent
MODEL_SIZE = "B"
DENOISE_CKPT = ROOT / "checkpoints/cano_B_10.63_t0_full10/cano_ep140.pth"
# LIP_CHECKPOINT_PATH = ROOT / "checkpoints/LIP/LIP_10_real_denoised_7.07_10imu_10.pth"
LIP_CHECKPOINT_PATH = ROOT / "pose_train/runs/finetune_20261105_132143_600506/last.pth"
SMPL_MODEL_FILE = ROOT / "models/SMPL_male.pkl"
GP_CHECKPOINT = ROOT / "stage_tran_gp/training_runs/vr30_finetune_20261105_2212/vrnet_fgp_lip_30hz.pth"
LIP_IMU_NUM = 10
LIP_ACC_SCALE = 30.0
LIP_NUM_JOINTS = 24
STAGE_TRAN_UNITY_OFFSET = (0.0, 1.0, 0.0)
device = torch.device("cpu")  # Selected in main(), no model/serial/viewer work on import.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", choices=["serial"], default="serial")
    parser.add_argument("--protocol", choices=["ble_uart", "garment147", "legacy341"], default="ble_uart")
    parser.add_argument("--sampling", choices=["latest"], default="latest")
    parser.add_argument("--port", default="COM6", help="Serial receiver port (default: COM6)")
    parser.add_argument("--baud", type=int, default=receiver.DEFAULT_BAUD)
    parser.add_argument("--upper-link", type=int, choices=[0, 1], default=0)
    parser.add_argument("--lower-missing-slot", type=int, choices=range(6), default=3)
    parser.add_argument("--serial-timeout", type=float, default=30.0)
    parser.add_argument("--serial-stale-timeout", type=float, default=30.0,
                        help="Exit after this many seconds without valid frames; shorter outages freeze the output")
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    parser.add_argument("--auto-calibrate", action="store_true", help="Skip Enter prompt; stand in T-pose before countdown")
    parser.add_argument("--mode", choices=["single_global", "single_global_michelle", "single_global_ybot"], default="single_global")
    parser.add_argument("--fps", type=int, choices=[30], default=30, help="FGP/LIP/StageTran inference rate")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    add_inference_arguments(parser)
    parser.set_defaults(backend="onnx", device="cpu")
    parser.add_argument("--model-size", "--model_size", "--cano-model-size", choices=tuple(CANO_SIZE_PRESETS), default=MODEL_SIZE)
    parser.add_argument("--cano-ckpt", "--denoise-ckpt", type=Path, default=DENOISE_CKPT)
    parser.add_argument("--lip-ckpt", type=Path, default=LIP_CHECKPOINT_PATH)
    parser.add_argument("--gp-ckpt", type=Path, default=GP_CHECKPOINT,
                        help="GP checkpoint; upstream training hashes are informational; used in gp mode")
    parser.add_argument("--smpl-model", type=Path, default=SMPL_MODEL_FILE)
    parser.add_argument("--translation-mode", choices=["gp"], default="gp",
                        help="GlobalPose velocity + original native physics (deployment bundle)")
    from stage_tran.runtime import add_runtime_arguments
    add_runtime_arguments(parser, threads=1)
    parser.add_argument("--perf-sync", action="store_true", help="Synchronize CUDA stage timings (adds overhead)")
    parser.add_argument("--max-frames", type=int, default=None, help="Exit after this many displayed predictions")
    for action in parser._actions:
        if action.dest in ("model_size", "cano_ckpt", "lip_ckpt", "gp_ckpt"):
            action.help = "Unused in ONNX deployment; network identity is read from --onnx-dir/manifest.json"

    args = parser.parse_args(argv)
    for name in ("serial_timeout", "serial_stale_timeout", "calibration_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error("--" + name.replace("_", "-") + " must be finite and positive")
    if args.baud <= 0 or args.stage_tran_cpu_threads < 0:
        parser.error("Invalid baud rate or CPU thread count")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    return args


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


def pack_sensor_data(rows):
    """Model order: upper 5 + lower 5; local m/s² and wxyz -> 120 floats."""
    rows = np.asarray(rows, dtype=np.float32)
    if rows.shape != (10, 7) or not np.isfinite(rows).all():
        raise ValueError("Expected finite IMU data with shape [10,7]")
    acc = torch.from_numpy(rows[:, :3].copy())
    quat = torch.from_numpy(rows[:, 3:].copy())
    norms = quat.norm(dim=-1, keepdim=True)
    if (norms < 1e-6).any():
        raise ValueError("Invalid calibration/IMU quaternion; keep still and recalibrate")
    rot = art.math.quaternion_to_rotation_matrix(quat / norms)
    return torch.cat((acc.reshape(-1), rot.reshape(-1))).tolist()


def latest_sensor_data(upper_order, lower_order):
    pair = receiver.get_latest_pair()
    if pair is None:
        raise RuntimeError("No upper/lower IMU pair available")
    return pack_sensor_data(np.concatenate((pair[0][upper_order], pair[1][lower_order])))


def wait_for_garment(manager, args):
    deadline = time.monotonic() + args.serial_timeout
    print("[Serial] 等待上下装的有效 IMU 数据…", flush=True)
    while receiver.get_latest_pair() is None:
        manager.check_health(stale_timeout=None)
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for upper and lower garment data")
        time.sleep(.05)
    manager.check_health(args.serial_stale_timeout)


def calibrate_garment(manager, server, args, upper_order, lower_order):
    wait_for_garment(manager, args)
    if not args.auto_calibrate:
        input("数据接收成功。准备站立 T-pose，按 Enter 开始校准倒计时：")
    print(f"[Calibration] 请保持 T-pose {args.calibration_seconds:g} 秒…", flush=True)
    deadline = time.monotonic() + args.calibration_seconds
    while time.monotonic() < deadline:
        manager.check_health(args.serial_stale_timeout)
        time.sleep(.05)
    manager.check_health(args.serial_stale_timeout)
    # Average quaternions after aligning their signs: q and -q are the same
    # rotation, but an ordinary arithmetic mean can cancel to zero.
    with receiver._buffer_lock:
        groups = [np.stack(list(buffer)[-60:])[:, order]
                  for buffer, order in ((receiver.data_up_buffer, upper_order),
                                        (receiver.data_down_buffer, lower_order))]
    averaged = []
    for group in groups:
        quats = group[:, :, 3:]
        signs = np.where((quats * quats[-1:]).sum(axis=-1, keepdims=True) < 0, -1, 1)
        averaged.append(np.concatenate((group[:, :, :3].mean(axis=0),
                                        (quats * signs).mean(axis=0)), axis=-1))
    server.set_calibrate_data(pack_sensor_data(np.concatenate(averaged)))
    server.conn.settimeout(1.0)
    print("[Calibration] 完成。FGP 滑窗预热 30 帧后开始预测。", flush=True)


def start_single_unity(server, run_unity_package=True):
    """Accept Unity on the main thread with a bounded wait, so Ctrl+C works."""
    from Driver.driver import run_mode_single_global, run_mode_single_global_michelle, run_mode_single_global_ybot
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 8888))
        listener.listen(1)
        listener.settimeout(.25)
        if run_unity_package:
            launcher = {"single_global_michelle": run_mode_single_global_michelle, "single_global_ybot": run_mode_single_global_ybot}.get(getattr(server, "unity_mode", "single_global"), run_mode_single_global)
            server.unity_process = launcher()
        print(f"[Unity] 等待 {getattr(server, 'unity_mode', 'single_global')} 播放器连接 127.0.0.1:8888…", flush=True)
        while True:
            try:
                server.conn, server.addr = listener.accept()
                return
            except socket.timeout:
                pass


def create_viewer(args):
    from Socket.UDP import DataProcessServer_FullBody
    from Utils import config
    from config import demo_mode

    clothes = config.device_config.jacket_6IMU
    pants = config.device_config.pants_5IMU
    server = DataProcessServer_FullBody(
        rotation_type="AXIS_ANGLE", part="body", config=[clothes, pants],
        mode=demo_mode.FULL, track_trans=True, run_unity_package=True,
        physics_optim=False, cali_pose="T", unity_mode=args.mode,
    )
    server.unity_start = lambda run_unity_package: start_single_unity(server, run_unity_package)
    return server, clothes["imu_order"], pants["imu_order"]


class RealtimePipeline:
    """FGP/LIP plus a selectable translation and physics path.

    ``legacy`` is the original StageTran path and physics optimizer.
    ``gp`` (default) is the trained GlobalPose velocity head and its double-tracking physics.
    """

    def __init__(self, args):
        self.args = args
        for path in (() if args.backend == "onnx" else (args.cano_ckpt, args.lip_ckpt)):
            if not path.is_file():
                raise FileNotFoundError(f"Required checkpoint not found: {path}")
        self.gp = None
        gp = args.translation_mode == "gp"
        if not args.smpl_model.is_file():
            raise FileNotFoundError(f"SMPL model not found: {args.smpl_model}")
        if gp and args.backend != "onnx" and not args.gp_ckpt.is_file():
            raise FileNotFoundError(f"GP checkpoint not found: {args.gp_ckpt}")
        bundle = OnnxBundle(args.onnx_dir, threads=args.onnx_threads) if args.backend == "onnx" else None
        if bundle:
            args.model_size = bundle.model_size
        self.denoiser = RealtimeIMUDenoiser(
            ckpt_path=str(args.cano_ckpt), model_size=args.model_size, window_size=30,
            chunk_size=4, stride=2, steps=1, interval=1, output_mode="causal_ema",
            ema_alpha=.08, acc_scale=30., use_fp16=device.type == "cuda",
            every_frame=True, torch_compile=False,
            onnx_model=bundle.flow_model() if bundle else None,
        )
        if bundle:
            self.pose = RealtimeLIPPredictor(runner=bundle.lip_runner())
        else:
            lip = build_lip_model()
            state = torch.load(str(args.lip_ckpt), map_location="cpu")
            lip.load_state_dict(state.get("model", state))
            lip.eval()
            self.pose = RealtimeLIPPredictor(lip)
        self.translation = None
        self.physics = None
        if gp:
            from stage_tran_gp.debug_adapter import DebugGPAdapter
            self.gp = DebugGPAdapter(
                args.smpl_model, args.gp_ckpt, cano_checkpoint=args.cano_ckpt,
                lip_checkpoint=args.lip_ckpt, upstream_hashes=bundle.checkpoint_hashes if bundle else None,
                network=OnnxGPNetwork(args.gp_onnx_dir or args.onnx_dir, threads=args.gp_onnx_threads) if bundle else None)
            if self.gp.config["fps"] != args.fps:
                raise ValueError("GP FPS must match the serial sampling rate")
        else:
            from stage_tran import OnlineGuarded
            from stage_tran.physics_optimizer import GlobalPosePhysicsOptimizer, PhysicsSettings
            self.translation = OnlineGuarded(args.smpl_model, assume_flat_floor=True, device=device)
            if bundle:
                bundle.configure_stage_tran(self.translation, threads=args.stage_tran_onnx_threads)
            if self.translation.config["fps"] != args.fps:
                raise ValueError("StageTran FPS must match the serial sampling rate")
            self.physics = GlobalPosePhysicsOptimizer(args.smpl_model, settings=PhysicsSettings(fps=args.fps))
        self.perf = FrameProfiler(synchronize=(lambda: torch.cuda.synchronize(device))
                                  if args.perf_sync and device.type == "cuda" else None)
        self.status = None
        self._clear_outage()

    def reset(self):
        for module in (self.denoiser, self.pose, self.translation, self.physics, self.gp, self.perf):
            if module is not None:
                module.reset()
        self.status = None
        self._clear_outage()

    def close(self):
        """Release the GP physics worker if it was started."""
        if self.gp is not None:
            self.gp.close()

    def _clear_outage(self):
        """Forget outage state; the next output starts from the inference origin."""
        self.gate = OutageGate()
        self.last_output = None
        self.last_translation = None
        self.anchor = None
        self.floor = None
        self.offset = torch.zeros(3)
        self.warmup_left = 0

    def _set_status(self, status):
        if status != self.status:
            print(f"\n[Realtime] {status}", flush=True)
            self.status = status

    def _restart(self, missing):
        """Reset all recurrent state after a long outage; output stays frozen.

        @param missing Number of 30 Hz ticks without new data.
        """
        print(f"\n[Outage] IMU 恢复，断流 {missing} 帧（约 {missing / self.args.fps:.2f} s）；"
              f"已重置 FGP/LIP，预热后从当前姿态重启跟踪", flush=True)
        self.denoiser.reset()
        self.pose.reset()
        if self.gp is not None:
            # hold_outage() already scheduled the tracker's own warmup and physics resume.
            return
        for module in (self.translation, self.physics):
            if module is not None:
                module.reset()
        if self.last_translation is not None:
            self.anchor = self.last_translation
            self.warmup_left = RESTART_WARMUP_FRAMES

    def _align(self, pose, tran):
        """Place the restarted inference frame, whose translation starts at zero.

        The horizontal position continues from the frozen output. Once a floor
        is known, the lowest sole is put on it; otherwise the frozen height is kept.

        @param pose Local SMPL rotations [24,3,3] of the first resumed frame.
        @param tran Its translation in the restarted frame [3].
        """
        offset = self.anchor - tran
        if self.floor is not None and self.translation is not None:
            foot = self.translation.foot
            _, soles = foot.forward(pose[None].to(self.translation.processing_device))
            offset[1] = self.floor - float(soles[0, ..., 1].min()) - float(tran[1])
        self.offset = offset
        self.anchor = None

    def _from_gp(self, result):
        """Copy a GP tracker result into the display buffer.

        @param result Tracker dict with pose/translation/diagnostics, or None.
        @returns Display ``(pose, translation)``, or the previous output if ``result`` is None.
        """
        if result is None:
            return self.last_output
        pose = result["pose"].detach().cpu()
        tran = result["translation"].detach().cpu()
        self._set_status(result["diagnostics"]["status"])
        self.last_output = pose, tran + tran.new_tensor(STAGE_TRAN_UNITY_OFFSET)
        return self.last_output

    def _step_gp(self, raw, server, measured):
        """GP velocity head and physics; freeze during outage, resume after warmup.

        @param raw Packed IMU frame; ignored when ``measured`` is False.
        @param server Calibrator providing ``calibrate``.
        @param measured False when either garment delivered no new valid frame.
        """
        perf = self.perf
        if not measured:
            self.gate.mark_missing()
            return self._from_gp(self.gp.hold(self.gate.long_outage))
        missing = self.gate.missing
        if self.gate.mark_measured():
            self._restart(missing)
        calibrated = server.calibrate(raw, acc_scale=30)
        acc = torch.as_tensor(calibrated[:30], dtype=torch.float32, device=device).reshape(10, 3) * 30
        rot = torch.as_tensor(calibrated[30:], dtype=torch.float32, device=device).reshape(10, 3, 3)
        acc, rot = perf.call("cano", self.denoiser.step, acc, rot)
        if len(self.denoiser.acc_buffer) < self.denoiser.window_size:
            return self._from_gp(self.gp.hold(True))

        def predict(acc, rot):
            return perf.call("pose", self.pose.step, acc, rot)

        from stage_tran.pose_packet_guard import invalid_imu_packets
        if self.gp.pose_guard.previous is None and bool(invalid_imu_packets(
            acc.detach().cpu()[None], rot.detach().cpu()[None],
        )[0]):
            return self.last_output
        result = perf.call("physics", self.gp.step_with_pose_predictor, predict, acc, rot)
        return self._from_gp(result)

    @torch.inference_mode()
    def step(self, raw, server, measured=True):
        """Advance one 30 Hz tick.

        Ticks without new data from both garments never reach FGP/LIP; the last
        output is repeated. After more than ``OutageGate.short_frames`` such
        ticks, all recurrent state restarts once data returns, and the output
        stays frozen until FGP and LIP have warmed up again.

        @param raw Packed IMU frame; ignored when ``measured`` is False.
        @param server Calibrator providing ``calibrate``.
        @param measured False when either garment delivered no new valid frame.
        @returns ``(pose, translation)`` to display, or None before the first output.
        """
        perf = self.perf
        perf.begin_frame()
        if self.gp is not None:
            return self._step_gp(raw, server, measured)
        if not measured:
            if self.gate.mark_missing() == self.gate.short_frames + 1:
                self._set_status("outage")
            return self.last_output
        missing = self.gate.missing
        if self.gate.mark_measured():
            self._restart(missing)
        # The receiver retains gravity. The existing T-pose calibrator removes
        # it once, rotates into the training frame, and scales acc by 1/30.
        calibrated = server.calibrate(raw, acc_scale=30)
        acc = torch.as_tensor(calibrated[:30], dtype=torch.float32, device=device).reshape(10, 3) * 30
        rot = torch.as_tensor(calibrated[30:], dtype=torch.float32, device=device).reshape(10, 3, 3)
        acc, rot = perf.call("cano", self.denoiser.step, acc, rot)
        if len(self.denoiser.acc_buffer) < self.denoiser.window_size:
            return self.last_output

        def predict(acc, rot):
            return perf.call("pose", self.pose.step, acc, rot)

        plane = None
        if self.translation is not None:
            with perf.measure("tran"):
                from stage_tran.pose_packet_guard import invalid_imu_packets
                if self.translation.pose_guard.previous is None and bool(invalid_imu_packets(
                    acc.detach().cpu()[None], rot.detach().cpu()[None],
                )[0]):
                    return self.last_output
                result = self.translation.step_with_pose_predictor(predict, acc, rot)
                pose, tran = result["pose"], result["translation"]
                status = result["diagnostics"]["status"]
                plane = result["diagnostics"].get("plane_y_m")
        else:
            pose, tran = predict(acc, rot)
            status = "tracking"
        if self.warmup_left:
            self.warmup_left -= 1
            return self.last_output
        with perf.measure("transfer"):
            pose, tran = pose.detach().cpu(), tran.detach().cpu()
        if self.anchor is not None:
            self._align(pose, tran)
            status = "resumed"
        tran = tran + self.offset
        if plane is not None:
            self.floor = float(plane) + float(self.offset[1])
        self._set_status(status)
        if self.physics is not None:
            failures = self.physics.failures
            pose, tran, info = perf.call("physics", self.physics.update, pose, tran)
            if info["qp_failures"] > failures:
                print("\n[Physics] QP failed; optimizer reset to current prediction", flush=True)
        if self.translation is None and self.physics is None:
            pose = pose.clone()
            pose[[12, 15]] = torch.eye(3, dtype=pose.dtype)
        self.last_translation = tran.clone()
        self.last_output = pose, tran + tran.new_tensor(STAGE_TRAN_UNITY_OFFSET)
        return self.last_output


def send_single_pose(server, pose, tran):
    """Send once; a failed packet requires a fresh Unity connection."""
    try:
        server.update_data_global(art.math.rotation_matrix_to_axis_angle(pose).reshape(-1), tran)
    except socket.timeout as error:
        raise ConnectionError("Unity 发送超时，请检查播放器是否仍在接收数据") from error
    except OSError as error:
        raise ConnectionError(f"Unity 连接已断开: {error}") from error


def run_realtime(manager, server, pipeline, args, upper_order, lower_order):
    """Sample the most recent upper/lower frames at 30 Hz; never drain a backlog.

    A tick counts as measured only if both garments delivered a new valid frame
    since the previous tick; otherwise the latest buffered frame is stale.
    """
    pipeline.reset()
    period = 1.0 / args.fps
    next_tick = time.monotonic()
    displayed = 0
    counts = manager.frame_counts()
    while args.max_frames is None or displayed < args.max_frames:
        time.sleep(max(0.0, next_tick - time.monotonic()))
        next_tick = max(next_tick + period, time.monotonic())
        manager.check_health(args.serial_stale_timeout)
        latest = manager.frame_counts()
        measured = all(new > old for new, old in zip(latest, counts))
        counts = latest
        raw = latest_sensor_data(upper_order, lower_order) if measured else None
        result = pipeline.step(raw, server, measured=measured)
        if result is None:
            continue
        pose, tran = result
        with pipeline.perf.measure("view"):
            send_single_pose(server, pose, tran)
        displayed += 1
        timing = pipeline.perf.commit(pipeline.status)
        if timing is not None:
            print("\r" + pipeline.perf.format(timing), end="", flush=True)
    return displayed


def close_viewer(server):
    conn = getattr(server, "conn", None)
    if conn is not None:
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        finally:
            conn.close()
    server.udp_client.close()


def main(argv=None):
    global device
    args = parse_args(argv)
    device = inference_device(args)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; use --device cpu")
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    from stage_tran.runtime import configure_runtime
    configure_runtime(args, device)
    print(f"[Realtime] {args.protocol}/{args.sampling}, {args.fps} Hz, "
          f"backend={args.backend}, translation={args.translation_mode}, {args.mode}/unity", flush=True)
    # Finish model loading before opening the port, so startup does not consume
    # or stale the calibration history. Missing FGP weights are fatal.
    pipeline = RealtimePipeline(args)
    manager = receiver.MultiPortManager(args.upper_link, args.lower_missing_slot,
                                        protocol=args.protocol, sampling=args.sampling)
    server = None
    try:
        server, upper_order, lower_order = create_viewer(args)
        receiver.reset_buffers()
        if not manager.connect_devices(port=args.port, baudrate=args.baud):
            raise ConnectionError("Cannot open serial receiver; check --port and close other serial programs")
        receiver.start_data_threads(manager, receiver.data_up_buffer, receiver.data_down_buffer)
        calibrate_garment(manager, server, args, upper_order, lower_order)
        run_realtime(manager, server, pipeline, args, upper_order, lower_order)
        return 0
    except KeyboardInterrupt:
        print("\n[Stop] 正在关闭串口与可视化连接…", flush=True)
        return 0
    except ConnectionError as error:
        print(f"\n[Stop] {error}", flush=True)
        return 1
    finally:
        try:
            pipeline.close()
        finally:
            try:
                manager.close_all()
            finally:
                if server is not None:
                    close_viewer(server)


if __name__ == "__main__":
    raise SystemExit(main())

