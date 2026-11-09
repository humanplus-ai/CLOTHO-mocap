"""Causal GRU for root velocity and five independent stationary probabilities."""
from __future__ import annotations

import torch
import torch.nn as nn
import copy

from stage_tran import config


class RootVelocityContactNet(nn.Module):
    """
    因果 GRU：输入姿态、IMU 与可选运动特征窗口，输出根速度与五点静止 logits。

    输出布局 ``[B, L, 9]``：
      - ``[:, :, 0]`` 竖直速度
      - ``[:, :, 1:4]`` 根系水平速度
      - ``[:, :, 4:9]`` 骨盆、左脚、右脚、左手、右手静止 logits

    An explicit six-channel layout is supported for existing two-foot weights.
    """

    def __init__(
        self,
        input_size: int = config.INPUT_SIZE,
        output_size: int = config.OUTPUT_SIZE,
        hidden_dim: int = config.HIDDEN_DIM,
        n_layers: int = config.GRU_LAYERS,
        dropout: float = config.DROPOUT,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        if self.output_size not in (config.LEGACY_OUTPUT_SIZE, config.OUTPUT_SIZE):
            raise ValueError("Expected 9 outputs (five stationary points) or 6 legacy outputs")
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.stationary_joints = (
            config.J_STATIONARY if self.output_size == config.OUTPUT_SIZE else config.J_CONTACT
        )
        self.contact_slice = slice(4, self.output_size)
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, self.output_size)
        self._window_graph = None
        self.cuda_graph_status = 'disabled'

    def enable_cuda_graph(self, enabled=True):
        self._window_graph = None
        self.cuda_graph_status = 'pending' if enabled and torch.cuda.is_available() else 'disabled'

    def _apply(self, fn, recurse=True):
        self._window_graph = None
        if getattr(self, 'cuda_graph_status', 'disabled') == 'enabled':
            self.cuda_graph_status = 'pending'
        return super()._apply(fn, recurse=recurse)

    def load_state_dict(self, *args, **kwargs):
        self._window_graph = None
        if self.cuda_graph_status == 'enabled':
            self.cuda_graph_status = 'pending'
        return super().load_state_dict(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            x: ``[B, L, F]`` 姿态特征
        Returns:
            含 ``y_hat`` / ``v_vert`` / ``v_horiz`` / ``contact_logits`` / ``contact_prob``
        """
        use_graph = (not self.training and torch.is_inference_mode_enabled()
                     and self.cuda_graph_status in ('pending', 'enabled'))
        y_hat = None
        if use_graph:
            if self._window_graph is None:
                try:
                    self._window_graph = _WindowGraph(self, x)
                    self.cuda_graph_status = 'enabled'
                    print('[GRU CUDA Graph] enabled', flush=True)
                except RuntimeError as error:
                    self.cuda_graph_status = 'eager'
                    print(f'[GRU CUDA Graph] eager fallback: {error}', flush=True)
            if self._window_graph is not None:
                if tuple(x.shape) == self._window_graph.shape:
                    y_hat = self._window_graph(x)
                else:
                    self._window_graph = None
                    self.cuda_graph_status = 'eager'
        if y_hat is None:
            h = self.input_proj(x)
            h, _ = self.gru(h)
            y_hat = self.head(h)
        contact_logits = y_hat[..., self.contact_slice]
        probability = torch.sigmoid(contact_logits)
        return {
            "y_hat": y_hat,
            "v_vert": y_hat[..., config.VEL_VERT_SLICE],
            "v_horiz": y_hat[..., config.VEL_HORIZ_SLICE],
            "contact_logits": contact_logits,
            "contact_prob": probability,
            "stationary_logits": contact_logits,
            "stationary_prob": probability,
        }


class _WindowGraph:
    """GPU replay of the fixed GRU window; CPU feature/physics state stays on CPU."""
    def __init__(self, model, sample):
        self.shape = tuple(sample.shape)
        self.proj = copy.deepcopy(model.input_proj).cuda().eval()
        self.gru = copy.deepcopy(model.gru).cuda().eval()
        self.head = copy.deepcopy(model.head).cuda().eval()
        self.x = torch.zeros(self.shape, device='cuda', dtype=sample.dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y = self._forward()

    def _forward(self):
        h, _ = self.gru(self.proj(self.x))
        return self.head(h)

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.y.to(x.device).clone()
