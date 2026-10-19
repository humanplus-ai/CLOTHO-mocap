"""根速度 + 双足接触率时序网络。"""
from __future__ import annotations

import torch
import torch.nn as nn

from stage_tran import config


class RootVelocityContactNet(nn.Module):
    """
    因果 GRU：输入姿态、IMU 与可选运动特征窗口，输出根速度与双足接触 logits。

    输出布局 ``[B, L, 6]``：
      - ``[:, :, 0]`` 竖直速度
      - ``[:, :, 1:4]`` 根系水平速度
      - ``[:, :, 4:6]`` 左右脚尖接触 logits（训练用 BCEWithLogits）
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

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            x: ``[B, L, F]`` 姿态特征
        Returns:
            含 ``y_hat`` / ``v_vert`` / ``v_horiz`` / ``contact_logits`` / ``contact_prob``
        """
        h = self.input_proj(x)
        h, _ = self.gru(h)
        y_hat = self.head(h)
        contact_logits = y_hat[..., config.CONTACT_SLICE]
        return {
            "y_hat": y_hat,
            "v_vert": y_hat[..., config.VEL_VERT_SLICE],
            "v_horiz": y_hat[..., config.VEL_HORIZ_SLICE],
            "contact_logits": contact_logits,
            "contact_prob": torch.sigmoid(contact_logits),
        }
