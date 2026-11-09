"""Unified live/offline FGP + LIP + Trans inference.

online_lip_garment.py selects the garment protocol; all runtime behavior lives here.
"""
import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.coinit_flags = 0

import numpy as np
import torch
import articulate as art
from Aplus.models import EasyLSTM
from PoseReconstruction.LIP_model import BiPoser
from neural_backbone import IMUCanonicalization
from hardware_boot.imu_calibration import ROOT_FORWARD_AXES

ROOT = Path(__file__).resolve().parent
LIP_IMU_NUM = 10
LIP_ACC_SCALE = 30.0
LIP_NUM_JOINTS = 24
LIP_CHECKPOINT_PATH = ROOT / "checkpoints/LIP/LIP_10_real_denoised_7.07_10imu_10.pth"
DENOISE_CKPT = ROOT / "checkpoints/canonicalization/U100hL7.07h_residual.pth"
SMPL_MODEL_FILE = ROOT / "models/SMPL_male.pkl"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA_GRAPH_ENABLED = False


def unity_args_setting(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--input', choices=('serial', 'offline'), default='serial')
    parser.add_argument('--protocol', choices=('garment147', 'legacy341'), default='garment147')
    parser.add_argument('--port', help='Default: automatically find the first CH340')
    parser.add_argument('--baud', type=int, default=460800)
    parser.add_argument('--sampling', choices=('latest',), default='latest')
    parser.add_argument('--upper-link', type=int, choices=(0, 1), default=0)
    parser.add_argument('--lower-missing-slot', type=int, choices=range(6), default=3)
    parser.add_argument('--serial-timeout', type=float, default=30.0)
    parser.add_argument('--serial-stale-timeout', type=float, default=2.0)
    parser.add_argument('--auto-calibrate', action='store_true')
    parser.add_argument('--root-forward-axis', choices=ROOT_FORWARD_AXES)
    parser.add_argument('--offline-path', type=Path,
                        help='Directory with calibrated acc.pt/rot.pt, recording directory, or raw sensor_data.txt')
    parser.add_argument('--offline-format', choices=('auto', 'tensor', 'recording', 'raw'), default='auto')
    parser.add_argument('--trans', choices=('current', 'c129'), default='current')
    parser.add_argument('--tran-profile', choices=('current', 'fivepoint'), default=None)
    parser.add_argument('--stage-tran', choices=('online_guarded', 'off'), default='online_guarded')
    parser.add_argument('--stage-tran-flat-floor', dest='stage_tran_flat_floor', action='store_true')
    parser.add_argument('--no-stage-tran-flat-floor', dest='stage_tran_flat_floor', action='store_false')
    parser.set_defaults(stage_tran_flat_floor=True)
    parser.add_argument('--physics-python', type=Path, help='Python 3.8 executable for c129')
    parser.add_argument('--print-prob', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--cuda-graph', dest='cuda_graph', action='store_true')
    parser.add_argument('--no-cuda-graph', dest='cuda_graph', action='store_false')
    parser.set_defaults(cuda_graph=True)
    parser.add_argument('--unity', dest='unity', action='store_true')
    parser.add_argument('--no-unity', dest='unity', action='store_false')
    parser.set_defaults(unity=True)
    parser.add_argument('--unity-headless', action='store_true')
    parser.add_argument('--unity-connect-timeout', type=float, default=120)
    parser.add_argument('--unity-height-offset', type=float, default=0)
    parser.add_argument('--fast', action='store_true', help='Offline only: run without 30 Hz pacing')
    parser.add_argument('--max-frames', type=int, default=0, help='Input frame limit; 0 means unlimited')
    parser.add_argument('--run-seconds', type=float, default=0)
    parser.add_argument('--output-dir', type=Path, help='New output directory for predictions and report')
    parser.add_argument('--record-inputs', action='store_true', help='Save calibrated inputs in bounded chunks')
    parser.add_argument('--smpl', type=Path, default=SMPL_MODEL_FILE)
    parser.add_argument('--lip-checkpoint', type=Path, default=LIP_CHECKPOINT_PATH)
    parser.add_argument('--fgp-checkpoint', type=Path, default=DENOISE_CKPT)
    args = parser.parse_args(argv)
    if args.tran_profile is None:
        args.tran_profile = 'fivepoint' if args.trans == 'c129' else 'current'
    if args.trans == 'c129' and (args.tran_profile != 'fivepoint' or args.stage_tran == 'off'):
        parser.error('--trans c129 requires fivepoint and an enabled StageTran')
    if args.stage_tran == 'off' and args.tran_profile == 'fivepoint':
        parser.error('--tran-profile fivepoint requires an enabled StageTran')
    if args.trans == 'current' and args.stage_tran != 'off' and not args.stage_tran_flat_floor:
        parser.error('Current Trans requires --stage-tran-flat-floor')
    if args.input == 'offline' and args.offline_path is None:
        parser.error('--input offline requires --offline-path')
    if args.input == 'serial' and (args.offline_path is not None or args.fast):
        parser.error('--offline-path and --fast require --input offline')
    if args.unity_headless and not args.unity:
        parser.error('--unity-headless requires Unity to be enabled')
    for name in ('serial_timeout', 'serial_stale_timeout', 'unity_connect_timeout'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(name + ' must be finite and positive')
    if not np.isfinite(args.unity_height_offset) or not np.isfinite(args.run_seconds) or args.run_seconds < 0:
        parser.error('Invalid height offset or run duration')
    if args.torch_threads < 1 or args.baud <= 0 or args.max_frames < 0:
        parser.error('Invalid thread count, baud rate or frame limit')
    return args


def normalize_rotation_matrix(rotation, check_det=True):
    # The successful 30 Hz frontend uses CPU SVD for these small matrices.
    if CUDA_GRAPH_ENABLED and rotation.device.type == 'cuda':
        matrix = rotation.reshape(-1, 3, 3).cpu()
        u, _, v = torch.svd(matrix)
        result = u.bmm(v.transpose(1, 2))
        if check_det:
            signs = torch.ones(len(matrix), 3, dtype=matrix.dtype)
            signs[:, -1] = torch.where(torch.linalg.det(result) < 0, -1.0, 1.0)
            result = (u * signs[:, None, :]).bmm(v.transpose(1, 2))
        return result.to(rotation.device).reshape(rotation.shape)
    return art.math.normalize_rotation_matrix(rotation, check_det=check_det)


def load_flowdit(flow_ckpt_path: str) -> IMUCanonicalization:
    model = IMUCanonicalization(
            pretrained_ae=None,
            cin_state=9,
            cin_cond=9,
            cout=9,
            depth=6,
            nhead=4,
            ffn=512,
            dropout=0.1,
            max_T=512,
            t_embed_dim=256,
            enc_d_model=384,
            enc_layers=4,
            enc_nhead=8
        ).to(device)

    state = torch.load(flow_ckpt_path, map_location="cpu", weights_only=False)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state, strict=True)
    model.enable_cuda_graph(CUDA_GRAPH_ENABLED)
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
        self.model = load_flowdit(ckpt_path)
        if torch_compile and hasattr(torch, "compile") and device.type == "cuda":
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
        smoothed_rot = normalize_rotation_matrix(smoothed_rot)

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
        rot = normalize_rotation_matrix(rot.detach().to(device=device, dtype=torch.float32))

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


def pack_lip_imu_frame(acc: torch.Tensor, rot: torch.Tensor, imu_num=LIP_IMU_NUM, acc_scale=LIP_ACC_SCALE):
    """Match LIP offline eval: root-relative acc/rot, acc/scale, rot as r6d."""
    acc = acc.float().clamp(-60.0, 60.0)
    rot = normalize_rotation_matrix(rot.float())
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
    def __init__(self, model: BiPoser, imu_num=LIP_IMU_NUM):
        self.model = model
        self.imu_num = imu_num
        self.input_dim = imu_num * 9
        self._graph = None
        self.cuda_graph_status = 'pending' if CUDA_GRAPH_ENABLED else 'disabled'
        self.reset()

    def reset(self):
        if self._graph is not None:
            for state, initial in zip(self._graph_states, self._initial_states):
                state.copy_(initial)
        self.h_s1 = None
        self.c_s1 = None
        self.h_s2 = None
        self.c_s2 = None

    def _init_lstm_state(self, lstm_module):
        h_0 = lstm_module.h_0.repeat(1, 1, 1)
        c_0 = lstm_module.c_0.repeat(1, 1, 1)
        return h_0, c_0

    @torch.inference_mode()
    def step(self, acc: torch.Tensor, rot: torch.Tensor):
        x = pack_lip_imu_frame(acc, rot, imu_num=self.imu_num).view(1, 1, -1).to(device)
        if self.cuda_graph_status == 'pending':
            try:
                self._capture_graph()
            except RuntimeError as error:
                self._graph = None
                self.cuda_graph_status = 'eager'
                print(f'[LIP CUDA Graph] eager fallback: {error}', flush=True)
        if self._graph is not None:
            self._graph_x.copy_(x)
            self._graph.replay()
            return self._graph_pose.clone(), torch.zeros(3, device=device)
        if self.h_s1 is None:
            h_0, c_0 = self._init_lstm_state(self.model.net_s1)
            out_1, self.h_s1, self.c_s1 = self.model.net_s1(x, h_0, c_0)
            h_0, c_0 = self._init_lstm_state(self.model.net_s2)
            out_2, self.h_s2, self.c_s2 = self.model.net_s2(torch.cat([x, out_1], dim=-1), h_0, c_0)
        else:
            out_1, self.h_s1, self.c_s1 = self.model.net_s1(x, self.h_s1, self.c_s1)
            out_2, self.h_s2, self.c_s2 = self.model.net_s2(
                torch.cat([x, out_1], dim=-1), self.h_s2, self.c_s2
            )

        pred_r6d = out_2.squeeze(0).squeeze(0).view(LIP_NUM_JOINTS, 6)
        pose_mat = art.math.r6d_to_rotation_matrix(pred_r6d)
        return pose_mat, torch.zeros(3, device=device)
    def _capture_graph(self):
        self._graph_x = torch.zeros(1, 1, self.input_dim, device=device)
        self._initial_states = [value.detach().clone()
                                for net in (self.model.net_s1, self.model.net_s2)
                                for value in self._init_lstm_state(net)]
        self._graph_states = [value.clone() for value in self._initial_states]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                self._graph_forward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_pose = self._graph_forward()
        for state, initial in zip(self._graph_states, self._initial_states):
            state.copy_(initial)
        self.cuda_graph_status = 'enabled'
        print('[LIP CUDA Graph] enabled', flush=True)

    def _graph_forward(self):
        out1, h1, c1 = self.model.net_s1(self._graph_x, self._graph_states[0], self._graph_states[1])
        out2, h2, c2 = self.model.net_s2(torch.cat((self._graph_x, out1), dim=-1),
                                       self._graph_states[2], self._graph_states[3])
        for state, value in zip(self._graph_states, (h1, c1, h2, c2)):
            state.copy_(value)
        return art.math.r6d_to_rotation_matrix(out2.reshape(24, 6))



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


def make_server(args, output):
    from Socket.UDP import DataProcessServer_FullBody
    from Utils import config
    from config import demo_mode
    upper, lower = config.device_config.jacket_6IMU, config.device_config.pants_5IMU
    server = DataProcessServer_FullBody(
        rotation_type='AXIS_ANGLE', part='body', config=[upper, lower],
        mode=demo_mode.FULL, track_trans=True, run_unity_package=True,
        physics_optim=False, cali_pose='T', unity_mode='single_global')
    # Calibration must complete without blocking on a viewer.
    server.unity_enabled = False
    server.root_forward_axis = args.root_forward_axis
    if server.root_forward_axis is None and args.input == 'serial' and args.protocol == 'garment147':
        server.root_forward_axis = '-z'
    server.unity_headless = args.unity_headless
    server.unity_connect_timeout = args.unity_connect_timeout
    server.unity_log_file = str(output / 'unity_player.log')
    return server, (upper['imu_order'], lower['imu_order'])


def raw_packet(acc, rot):
    return torch.cat((acc.reshape(-1), rot.reshape(-1))).tolist()


def calibrate_packet(server, values):
    calibrated = torch.as_tensor(server.calibrate(values, acc_scale=30), dtype=torch.float32)
    return calibrated[:30].reshape(10, 3) * 30, calibrated[30:].reshape(10, 3, 3)


def save_calibration(server, output):
    torch.save(dict(smpl2imu=server.smpl2imu, device2bone=server.device2bone,
                    root_forward_axis=server.root_forward_axis), output / 'calibration.pt')


class SerialSource:
    def __init__(self, args, server, orders, output):
        from hardware_boot import receive_085_COM as receiver
        self.receiver, self.args, self.server = receiver, args, server
        self.orders, self.output = orders, output
        self.manager = receiver.MultiPortManager(args.upper_link, args.lower_missing_slot,
                                                protocol=args.protocol, sampling=args.sampling)

    def prepare(self):
        self.receiver.reset_buffers()
        if not self.manager.connect_devices(port=self.args.port, baudrate=self.args.baud):
            raise RuntimeError('Cannot open receiver; check CH340, port and other serial programs')
        self.receiver.start_data_threads(self.manager, self.receiver.data_up_buffer, self.receiver.data_down_buffer)
        deadline = time.monotonic() + self.args.serial_timeout
        while self.receiver.get_latest_pair() is None:
            self.manager.check_health(stale_timeout=None)
            if time.monotonic() >= deadline:
                raise TimeoutError('No complete upper/lower garment data received')
            time.sleep(.05)
        if not self.args.auto_calibrate:
            input('Stand in the calibration pose, then press Enter: ')
        for remaining in range(5, 0, -1):
            self.manager.check_health(self.args.serial_stale_timeout)
            print(f'Keep standing still: {remaining}', flush=True)
            time.sleep(1)
        self.manager.check_health(self.args.serial_stale_timeout)
        packet = self.receiver.calibration_data(*self.orders)
        acceleration = torch.as_tensor(packet[:, :3], dtype=torch.float32)
        rotation = art.math.quaternion_to_rotation_matrix(torch.as_tensor(packet[:, 3:7], dtype=torch.float32))
        self.server.set_calibrate_data(raw_packet(acceleration, rotation))
        save_calibration(self.server, self.output)

    def sample(self, index):
        self.manager.check_health(self.args.serial_stale_timeout)
        pair = self.receiver.get_latest_pair()
        if pair is None:
            raise RuntimeError('Garment buffers became empty')
        packet = np.concatenate((pair[0][self.orders[0]], pair[1][self.orders[1]]), axis=0)
        acceleration = torch.as_tensor(packet[:, :3], dtype=torch.float32)
        rotation = art.math.quaternion_to_rotation_matrix(torch.as_tensor(packet[:, 3:7], dtype=torch.float32))
        return calibrate_packet(self.server, raw_packet(acceleration, rotation))

    def close(self):
        self.manager.close_all()


class OfflineSource:
    """Read already calibrated tensors or apply the original raw-text calibration."""
    def __init__(self, args, server, orders, output):
        self.args, self.server, self.output = args, server, output
        self.path = args.offline_path.resolve()
        self.raw = None

    def prepare(self):
        path, kind = self.path, self.args.offline_format
        if kind == 'auto':
            kind = ('raw' if path.is_file() else 'recording'
                    if (path / 'metadata.json').is_file() or (path / 'report.json').is_file() else 'tensor')
        if kind == 'tensor':
            self.acc = torch.load(path / 'acc.pt', map_location='cpu', weights_only=False).float()
            self.rot = torch.load(path / 'rot.pt', map_location='cpu', weights_only=False).float()
            if self.acc.ndim == 4 and self.acc.shape[-1] == 1:
                self.acc = self.acc.squeeze(-1)
            if self.acc.shape[1] == 11:
                self.acc, self.rot = self.acc[:, [0,1,2,3,4,6,7,8,9,10]], self.rot[:, [0,1,2,3,4,6,7,8,9,10]]
        elif kind == 'recording':
            original = (path / 'metadata.json').is_file()
            metadata = json.loads((path / ('metadata.json' if original else 'report.json')).read_text(encoding='utf-8'))
            if metadata.get('fps') != 30 or (original and metadata.get('format') != 'garment_model_inputs'):
                raise ValueError('Expected a 30 Hz garment_model_inputs recording')
            arrays, segments = [], []
            for name in metadata['chunks' if original else 'input_chunks']:
                chunk = (path / name).resolve()
                if not chunk.is_relative_to(path):
                    raise ValueError('Recording chunk must be inside the recording directory')
                with np.load(chunk, allow_pickle=False) as data:
                    if original:
                        arrays.append(data['calibrated'].copy())
                    else:
                        arrays.append(np.concatenate((data['acc'].reshape(-1, 30),
                                                      data['rot'].reshape(-1, 90)), axis=1))
                    segments.append(data['segment_id'].copy())
            if not arrays:
                raise ValueError('Recording has no input chunks; record with --record-inputs')
            values = torch.as_tensor(np.concatenate(arrays), dtype=torch.float32)
            self.segments = np.concatenate(segments)
            self.acc = values[:, :30].reshape(-1, 10, 3) * (30 if original else 1)
            self.rot = values[:, 30:].reshape(-1, 10, 3, 3)
        else:
            if path.is_dir():
                path = path / 'sensor_data.txt'
            values = []
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    values.append([float(v) for v in line.strip().split(',')[1:] if v.strip()])
            raw = torch.tensor(values, dtype=torch.float32)
            if raw.ndim != 2 or raw.shape[1] not in (120, 132):
                raise ValueError('Raw text rows must contain timestamp + 10/11 IMU acceleration and rotation values')
            count = raw.shape[1] // 12
            self.acc = raw[:, :count*3].reshape(-1, count, 3)
            self.rot = raw[:, count*3:].reshape(-1, count, 3, 3)
            if count == 11:
                self.acc, self.rot = self.acc[:, [0,1,2,3,4,6,7,8,9,10]], self.rot[:, [0,1,2,3,4,6,7,8,9,10]]
            self.raw = True
        count = len(self.acc)
        if count == 0 or self.acc.shape != (count, 10, 3) or self.rot.shape != (count, 10, 3, 3):
            raise ValueError('Expected nonempty aligned acc [T,10,3] and rot [T,10,3,3]')
        if not torch.isfinite(self.acc).all() or not torch.isfinite(self.rot).all():
            raise ValueError('Offline inputs contain nonfinite values')
        if not hasattr(self, 'segments'):
            self.segments = np.zeros(count, dtype=np.int64)
        if self.segments.shape != (count,):
            raise ValueError('Recording segments must align with every input frame')
        if self.raw:
            self.server.set_calibrate_data(raw_packet(self.acc[:60].mean(0), self.rot[:60].mean(0)))
            save_calibration(self.server, self.output)
        print(f'Offline source: {count} frames, {kind}, 30 Hz', flush=True)

    def sample(self, index):
        if index >= len(self.acc):
            raise StopIteration
        if self.raw:
            return calibrate_packet(self.server, raw_packet(self.acc[index], self.rot[index]))
        return self.acc[index], self.rot[index]

    def close(self):
        pass


class PredictionWriter:
    """Bound memory during long live sessions; commit outputs in 300-frame chunks."""
    def __init__(self, output, record_inputs=False):
        self.output, self.record_inputs = output, record_inputs
        self.rows, self.inputs, self.chunks, self.input_chunks = [], [], [], []
        self.count = 0

    def add_input(self, index, acc, rot, segment=0):
        if self.record_inputs:
            self.inputs.append((index, acc.numpy().copy(), rot.numpy().copy(), segment))
            if len(self.inputs) >= 300:
                self.flush_inputs()

    def flush_inputs(self):
        if self.inputs:
            name = f'inputs_{len(self.input_chunks):06d}.npz'
            np.savez(self.output / name, source_frame=[r[0] for r in self.inputs],
                     segment_id=[r[3] for r in self.inputs],
                     acc=np.stack([r[1] for r in self.inputs]), rot=np.stack([r[2] for r in self.inputs]))
            self.input_chunks.append(name)
            self.inputs.clear()

    def add(self, index, result, frontend_ms, physics_ms):
        self.rows.append(dict(source_frame=index, pose=result['pose'].cpu().numpy().copy(),
                              segment_id=result.get('segment_id', 0),
                              translation=result['translation'].cpu().numpy().copy(),
                              stationary_prob=result['stationary_prob'].cpu().numpy().copy(),
                              ready=result['ready'], status=result['diagnostics']['status'],
                              frontend_ms=frontend_ms, physics_ms=physics_ms))
        self.count += 1
        if len(self.rows) >= 300:
            self.flush()

    def flush(self):
        if self.rows:
            name = f'predictions_{len(self.chunks):06d}.npz'
            np.savez_compressed(self.output / name, **{key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]})
            self.chunks.append(name)
            self.rows.clear()

    def close(self):
        self.flush()
        self.flush_inputs()


def load_models(args):
    lip_model = build_lip_model()
    state = torch.load(args.lip_checkpoint, map_location='cpu', weights_only=False)
    lip_model.load_state_dict(state['model'], strict=True)
    lip = RealtimeLIPPredictor(lip_model.eval())
    denoiser = RealtimeIMUDenoiser(str(args.fgp_checkpoint), window_size=30, steps=1,
                                  output_mode='causal_ema', ema_alpha=.08, use_fp16=device.type == 'cuda',
                                  every_frame=True, torch_compile=False)
    stage = None
    if args.stage_tran != 'off':
        from stage_tran import OnlineGuarded
        stage = OnlineGuarded(args.smpl, assume_flat_floor=args.stage_tran_flat_floor, device='cpu',
                              profile=args.tran_profile, trans=args.trans,
                              physics_python=args.physics_python, cuda_graph=CUDA_GRAPH_ENABLED)
    return denoiser, lip, stage


def frontend(denoiser, lip, stage, acc, rot):
    acc, rot = denoiser.step(acc.to(device), rot.to(device))
    if len(denoiser.acc_buffer) < denoiser.window_size:
        return None
    if stage is not None:
        return stage.prepare(lip.step, acc, rot)
    pose, translation = lip.step(acc, rot)
    return dict(pose=pose.cpu(), translation=translation.cpu(), ready=True,
                stationary_prob=torch.empty(0), diagnostics={'status': 'pose_only'})


def main(argv=None):
    global device, CUDA_GRAPH_ENABLED
    args = unity_args_setting(argv)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    CUDA_GRAPH_ENABLED = args.cuda_graph and device.type == 'cuda'
    torch.set_num_threads(args.torch_threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = (args.output_dir or ROOT / 'logs' / ('inference_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    stop, packets = threading.Event(), queue.Queue(maxsize=2)
    producer = None
    server = source = stage = denoiser = lip = writer = None
    failures = []
    report = dict(input=args.input, protocol=args.protocol, trans=args.trans, tran_profile=args.tran_profile,
                  device=str(device), cuda_graph_requested=args.cuda_graph, fps=30, physics_fps=60 if args.trans == 'c129' else None,
                  frames_in=0, frames_out=0, error=None)
    started = None
    try:
        server, orders = make_server(args, output)
        source = (SerialSource if args.input == 'serial' else OfflineSource)(args, server, orders, output)
        denoiser, lip, stage = load_models(args)
        # Allocate graph/solver workspaces using synthetic frames, then reset all state.
        print(f'Preparing models: trans={args.trans}, profile={args.tran_profile}, device={device}', flush=True)
        with torch.inference_mode():
            for _ in range(60):
                row = frontend(denoiser, lip, stage, torch.zeros(10, 3), torch.eye(3).repeat(10, 1, 1))
                if row is not None and stage is not None:
                    stage.finish(row)
            denoiser.reset()
            lip.reset()
            if stage is not None:
                stage.reset()
        source.prepare()
        server.unity_enabled = args.unity
        server.unity_start(run_unity_package=True)
        writer = PredictionWriter(output, args.record_inputs)

        def put(item):
            while not stop.is_set():
                try:
                    packets.put(item, timeout=.1)
                    return True
                except queue.Full:
                    pass
            return False

        def produce():
            try:
                with torch.inference_mode():
                    index, segment = 0, None
                    while not stop.is_set():
                        if args.max_frames and index >= args.max_frames:
                            break
                        if args.run_seconds and index >= int(args.run_seconds * 30):
                            break
                        if not args.fast:
                            # Do not burst through stale live samples after a stall.
                            planned = started + index / 30
                            if args.input == 'serial' and index:
                                planned = max(planned, last_sampled + 1/30)
                            if stop.wait(max(0, planned - time.perf_counter())):
                                break
                        try:
                            acc, rot = source.sample(index)
                        except StopIteration:
                            break
                        last_sampled = time.perf_counter()
                        current_segment = int(source.segments[index]) if hasattr(source, 'segments') else 0
                        if current_segment != segment:
                            if segment is not None:
                                # Queue a reset barrier so no old request reaches the new physics state.
                                acknowledged = threading.Event()
                                if not put(('reset', acknowledged)):
                                    break
                                while not stop.is_set() and not acknowledged.wait(.1):
                                    pass
                                if stop.is_set():
                                    break
                                denoiser.reset()
                                lip.reset()
                                if stage is not None:
                                    stage.reset()
                            segment = current_segment
                        writer.add_input(index, acc, rot, segment)
                        began = time.perf_counter()
                        row = frontend(denoiser, lip, stage, acc, rot)
                        report['frames_in'] += 1
                        if row is not None:
                            row['segment_id'] = segment
                            if not put(('frame', index, row, (time.perf_counter()-began)*1000)):
                                break
                        index += 1
            except BaseException as error:
                failures.append(error)
            finally:
                put(('end',))

        started = time.perf_counter()
        producer = threading.Thread(target=produce, name='causal-frontend', daemon=True)
        producer.start()
        last_print, print_count = started, 0
        while True:
            try:
                item = packets.get(timeout=.5)
            except queue.Empty:
                if not producer.is_alive():
                    break
                continue
            if item[0] == 'end':
                break
            if item[0] == 'reset':
                item[1].set()
                continue
            _, index, row, front_ms = item
            began = time.perf_counter()
            if stage is not None:
                row = stage.finish(row)
            physics_ms = (time.perf_counter()-began)*1000
            if args.unity:
                translation = row['translation'].clone()
                translation[1] += args.unity_height_offset
                server.update_data_global(pose_mat_to_repr(row['pose'], 'AXIS_ANGLE'), translation)
            writer.add(index, row, front_ms, physics_ms)
            if args.print_prob:
                from stage_tran.config import STATIONARY_NAMES
                probability = row['stationary_prob'].tolist()
                names = STATIONARY_NAMES if len(probability) == 5 else ('left_foot', 'right_foot')
                print('[prob] ' + ' '.join(f'{name}={value:.4f}' for name, value in zip(names, probability)), flush=True)
            print_count += 1
            now = time.perf_counter()
            if now-last_print >= 1:
                print(f'FPS: {print_count/(now-last_print):.2f} | frontend: {front_ms:.1f} ms | '
                      f'physics: {physics_ms:.1f} ms | frame: {index} | {row["diagnostics"]["status"]}', flush=True)
                last_print, print_count = now, 0
        producer.join()
        if failures:
            raise failures[0]
    except KeyboardInterrupt:
        report['error'] = 'KeyboardInterrupt'
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(report['error'], flush=True)
    finally:
        stop.set()
        if producer is not None:
            producer.join(timeout=30)
        if source is not None:
            source.close()
        if stage is not None:
            stage.close()
        if server is not None:
            server.close_unity()
            server.udp_client.close()
        if writer is not None:
            writer.close()
            report.update(frames_out=writer.count, prediction_chunks=writer.chunks, input_chunks=writer.input_chunks)
        if denoiser is not None:
            report['fgp_cuda_graph'] = denoiser.model.cuda_graph_status
        if lip is not None:
            report['lip_cuda_graph'] = lip.cuda_graph_status
        if stage is not None:
            report['gru_cuda_graph'] = stage.stage.model.cuda_graph_status
            report['stationary_joints'] = stage.stage.model.stationary_joints
            report['physics_worker'] = stage.physics.worker_config if stage.physics is not None else None
        report['elapsed_seconds'] = None if started is None else time.perf_counter()-started
        (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Results: ' + str(output), flush=True)
    return 0 if report['error'] is None else 130 if report['error'] == 'KeyboardInterrupt' else 1


if __name__ == '__main__':
    raise SystemExit(main())
