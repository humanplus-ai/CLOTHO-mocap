"""Causal LIP pose inference for viewer export (matches GreenOutfit evaluation)."""

from __future__ import annotations

from pathlib import Path

import torch

import articulate as art
from Aplus.models import EasyLSTM
from PoseReconstruction.LIP_model import BiPoser

from stage_tran.cuda_replay import capture_cuda_graph
from stage_tran.pose_packet_guard import invalid_imu_packets

FGP_ROOT = Path(__file__).resolve().parents[2]
LIP_CHECKPOINT = FGP_ROOT / "checkpoints" / "LIP" / "LIP_10_real_denoised_7.07_10imu_10.pth"
IMU_NUM = 10
ACC_SCALE = 30.0
NUM_JOINTS = 24


def pack_lip_imu_frame(acc: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Root-relative acc/rot features, acc scaled, rotations as r6d."""
    acc = acc.float().clamp(-60.0, 60.0)
    rot = art.math.normalize_rotation_matrix(rot.float())
    acc_rooted = torch.cat([acc[: IMU_NUM - 1] - acc[IMU_NUM - 1], acc[IMU_NUM - 1 :]], dim=0)
    acc_rooted = acc_rooted @ rot[IMU_NUM - 1]
    rot_rooted = torch.cat(
        [torch.matmul(rot[IMU_NUM - 1].transpose(0, 1), rot[: IMU_NUM - 1]), rot[IMU_NUM - 1 :]],
        dim=0,
    )
    acc_feat = (acc_rooted / ACC_SCALE).reshape(-1)
    rot_r6d = art.math.rotation_matrix_to_r6d(rot_rooted.reshape(-1, 3, 3)).reshape(IMU_NUM, 6)
    return torch.cat([acc_feat, rot_r6d.reshape(-1)], dim=-1)


class LipLSTMRunner:
    """Two-stage LIP LSTM. On CUDA the step is captured and replayed."""

    def __init__(self, model: BiPoser):
        self.model = model
        self.device = next(model.parameters()).device
        self.graph = None
        self.failed = False
        self.h_s1 = self.c_s1 = self.h_s2 = self.c_s2 = None

    def reset(self):
        self.h_s1 = self.c_s1 = self.h_s2 = self.c_s2 = None
        if self.graph is not None:
            with torch.inference_mode(False):
                with torch.no_grad():
                    self.hs1.copy_(self.model.net_s1.h_0)
                    self.cs1.copy_(self.model.net_s1.c_0)
                    self.hs2.copy_(self.model.net_s2.h_0)
                    self.cs2.copy_(self.model.net_s2.c_0)

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        if self.h_s1 is None:
            self.h_s1 = self.model.net_s1.h_0.detach().clone()
            self.c_s1 = self.model.net_s1.c_0.detach().clone()
            self.h_s2 = self.model.net_s2.h_0.detach().clone()
            self.c_s2 = self.model.net_s2.c_0.detach().clone()
        out_1, self.h_s1, self.c_s1 = self.model.net_s1(x, self.h_s1, self.c_s1)
        out_2, self.h_s2, self.c_s2 = self.model.net_s2(
            torch.cat([x, out_1], dim=-1), self.h_s2, self.c_s2,
        )
        return out_2

    def _capture(self, x: torch.Tensor):
        self.model.eval()
        self.model.net_s1.lstm.flatten_parameters()
        self.model.net_s2.lstm.flatten_parameters()
        self.static_x = x.detach().clone()
        self.hs1 = self.model.net_s1.h_0.detach().clone()
        self.cs1 = self.model.net_s1.c_0.detach().clone()
        self.hs2 = self.model.net_s2.h_0.detach().clone()
        self.cs2 = self.model.net_s2.c_0.detach().clone()
        self.static_out = torch.empty(1, 1, NUM_JOINTS * 6, device=self.device, dtype=x.dtype)

        def run():
            out_1, h1, c1 = self.model.net_s1(self.static_x, self.hs1, self.cs1)
            self.hs1.copy_(h1)
            self.cs1.copy_(c1)
            out_2, h2, c2 = self.model.net_s2(
                torch.cat([self.static_x, out_1], dim=-1), self.hs2, self.cs2,
            )
            self.hs2.copy_(h2)
            self.cs2.copy_(c2)
            self.static_out.copy_(out_2)

        self.graph = capture_cuda_graph(run)
        self.hs1.copy_(self.model.net_s1.h_0)
        self.cs1.copy_(self.model.net_s1.c_0)
        self.hs2.copy_(self.model.net_s2.h_0)
        self.cs2.copy_(self.model.net_s2.c_0)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.device.type != "cuda" or self.failed:
            return self._eager(x)
        if self.graph is None:
            try:
                with torch.inference_mode(False):
                    with torch.no_grad():
                        self._capture(x)
            except Exception as exc:
                self.failed = True
                self.graph = None
                print(f"[LIP] CUDA graph disabled: {exc}", flush=True)
                return self._eager(x)
        with torch.inference_mode(False):
            with torch.no_grad():
                self.static_x.copy_(x)
                self.graph.replay()
                return self.static_out.detach().clone()


class RealtimeLIPPredictor:
    """Frame-wise BiPoser; LSTM state advances only on valid IMU packets."""

    def __init__(self, model: BiPoser, device: torch.device):
        self.model = model
        self.device = device
        self.runner = LipLSTMRunner(model)
        self.reset()

    def reset(self):
        self.runner.reset()

    @torch.inference_mode()
    def step(self, acc: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        x = pack_lip_imu_frame(acc, rot).view(1, 1, -1).to(self.device)
        pred_r6d = self.runner.forward(x).squeeze(0).squeeze(0).view(NUM_JOINTS, 6)
        return art.math.r6d_to_rotation_matrix(pred_r6d)


def build_lip_model(device: torch.device) -> BiPoser:
    model_s1 = EasyLSTM(
        n_input=IMU_NUM * 9,
        n_hidden=256,
        n_output=NUM_JOINTS * 3,
        n_lstm_layer=2,
        bidirectional=False,
        output_type="seq",
        act_func="tanh",
        dropout=0.2,
    ).to(device)
    model_s2 = EasyLSTM(
        n_input=IMU_NUM * 9 + NUM_JOINTS * 3,
        n_hidden=256,
        n_output=NUM_JOINTS * 6,
        n_lstm_layer=2,
        bidirectional=False,
        output_type="seq",
        act_func="tanh",
        dropout=0.2,
    ).to(device)
    return BiPoser(net_s1=model_s1, net_s2=model_s2, export_mode=True).to(device)


def load_lip_predictor(device: torch.device, checkpoint: Path | None = None) -> RealtimeLIPPredictor:
    checkpoint = LIP_CHECKPOINT if checkpoint is None else Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LIP checkpoint not found: {checkpoint}")
    model = build_lip_model(device)
    model.restore(str(checkpoint))
    model.eval()
    return RealtimeLIPPredictor(model, device)


@torch.inference_mode()
def infer_lip_poses(acc: torch.Tensor, rot: torch.Tensor, predictor: RealtimeLIPPredictor, *, progress_callback=None) -> torch.Tensor:
    """Causal poses [T,24,3,3]; invalid packets repeat the last LIP output without LSTM updates."""
    if len(acc) != len(rot):
        raise ValueError("acc and rot must have the same length")
    predictor.reset()
    poses: list[torch.Tensor] = []
    previous: torch.Tensor | None = None
    for index in range(len(acc)):
        invalid = bool(invalid_imu_packets(acc[index : index + 1], rot[index : index + 1])[0])
        if invalid:
            if previous is None:
                raise ValueError(f"Cannot initialize LIP from invalid IMU at frame {index}")
            pose = previous.clone()
        else:
            pose = predictor.step(acc[index], rot[index])
            previous = pose.detach()
        poses.append(pose.cpu())
        if progress_callback is not None:
            progress_callback(1)
    stacked = torch.stack(poses)
    if stacked.shape[1:] != (NUM_JOINTS, 3, 3):
        raise ValueError(f"Expected LIP poses [T,24,3,3], got {tuple(stacked.shape)}")
    return stacked
