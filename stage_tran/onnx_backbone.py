"""Optional FP32 ONNX forward for StageTran's independent window GRU.

Only input_proj/GRU/head are exported. Contact refinement, learned residuals,
geometry, observer and physics remain in the existing streaming code. Every
call starts the GRU from zero, matching RootVelocityContactNet.forward().
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn


class StageTranExport(nn.Module):
    """A copied CPU backbone returning only the last frame of a fixed window."""

    def __init__(self, model):
        super().__init__()
        self.input_size = int(model.input_size)
        self.input_proj = deepcopy(model.input_proj).cpu().float()
        self.gru = deepcopy(model.gru).cpu().float()
        self.head = deepcopy(model.head).cpu().float()
        directions = 2 if self.gru.bidirectional else 1
        self.register_buffer("zero_state", torch.zeros(self.gru.num_layers * directions, 1,
                                                       self.gru.hidden_size))
        self.eval()

    def forward(self, features):
        hidden = self.input_proj(features)
        hidden, _ = self.gru(hidden, self.zero_state)
        return self.head(hidden[:, -1])


class OnnxStageBackbone:
    """Stateless CPU callable: window [30,F] -> y_hat of last frame [6]."""

    def __init__(self, session, *, input_size, window_len=30):
        self.session = session
        self.input_size = int(input_size)
        self.window_len = int(window_len)

    @classmethod
    def from_file(cls, path, *, input_size, window_len=30, threads=1):
        from onnx_inference import cpu_session

        return cls(cpu_session(Path(path), threads), input_size=input_size, window_len=window_len)

    def __call__(self, window):
        if window.device.type != "cpu":
            raise ValueError("ONNX StageTran expects a CPU window")
        if tuple(window.shape) != (self.window_len, self.input_size):
            raise ValueError(f"ONNX StageTran expects [{self.window_len},{self.input_size}] features")
        features = np.ascontiguousarray(window.detach().numpy(), dtype=np.float32)[None]
        output = self.session.run(["y_last"], {"features": features})[0]
        return torch.from_numpy(output[0])


def export_stage_backbone(model, path, window_len=30):
    """Export the copied FP32 backbone and verify zero/normal/large inputs.

    Returns a small numerical verification report. The caller owns bundle
    staging, manifest/checkpoint hashes and atomic publication of the file.
    The source model's modules, device and training flags are preserved.
    """
    from export_online_onnx import export_graph

    if window_len < 1:
        raise ValueError("window_len must be positive")
    exported = StageTranExport(model)
    path = Path(path)
    dummy = torch.zeros(1, window_len, exported.input_size)
    export_graph(exported, (dummy,), path, ["features"], ["y_last"])
    runner = OnnxStageBackbone.from_file(path, input_size=exported.input_size, window_len=window_len)
    generator = torch.Generator().manual_seed(20261108)
    maximum = 0.
    with torch.inference_mode():
        for scale in (0., .2, 2.):
            features = torch.randn(dummy.shape, generator=generator) * scale
            expected = exported(features)[0].numpy()
            actual = runner(features[0]).numpy()
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return dict(max_abs=maximum, input_size=exported.input_size, window_len=int(window_len),
                recurrent_state="zero_for_every_window", dtype="float32")
