"""Exact VR subnetwork architecture of local GlobalPose Full_GR_OV_10."""
import torch

from .common import DEFAULT_WEIGHTS, local_path


class StationaryVelocityNet(torch.nn.Module):
    def __init__(self, checkpoint=DEFAULT_WEIGHTS, device="cpu"):
        super().__init__()
        self.rnn = torch.nn.LSTM(267, 512, 3, dropout=.4)
        self.linear2 = torch.nn.Linear(512, 9)
        self.init_net = torch.nn.Sequential(
            torch.nn.Linear(9, 512), torch.nn.ReLU(), torch.nn.Linear(512, 1536),
            torch.nn.ReLU(), torch.nn.Linear(1536, 3072), torch.nn.Identity())
        checkpoint = local_path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VR checkpoint missing: {checkpoint}. Run python -m stage_tran_gp.prepare")
        bundle = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.metadata = bundle.get("model_metadata", {})
        self.fps = int(self.metadata.get("fps", 60))
        if self.fps not in (30, 60):
            raise ValueError("Unsupported VR checkpoint frame rate")
        if self.metadata and (self.metadata.get("feature_contract") != "fgp_lip_gp267_v1"
                              or self.metadata.get("input_size", 267) != 267
                              or self.metadata.get("output_size", 9) != 9):
            raise ValueError("Unsupported VR checkpoint feature contract")
        state = bundle.get("state_dict", bundle)
        if any(k.startswith("vrnet.") for k in state):
            state = {k[6:]: v for k, v in state.items() if k.startswith("vrnet.")}
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError("Non-finite VR checkpoint")
        self.load_state_dict(state, strict=True)
        self.to(device).eval()
        self.reset()

    def initial_state(self, batch_size=1):
        """Deployment-matched zero9 initialization; differentiable in training."""
        reference = self.linear2.weight
        h, c = self.init_net(reference.new_zeros(batch_size, 9)).view(batch_size, 2, 3, 512).permute(1, 2, 0, 3)
        return h.contiguous(), c.contiguous()

    def forward(self, features, state=None):
        """Trainable sequence forward, features [time,batch,267]."""
        if features.ndim != 3 or features.shape[-1] != 267:
            raise ValueError("Expected features [time,batch,267]")
        if state is None:
            state = self.initial_state(features.shape[1])
        output, state = self.rnn(features, state)
        return self.linear2(output), state

    @torch.inference_mode()
    def reset(self):
        self.state = self.initial_state()

    @torch.inference_mode()
    def step(self, features):
        if features.shape != (267,) or not torch.isfinite(features).all():
            raise ValueError("VR expects finite 267-D features")
        # A single CPU frame is faster without oneDNN's sequence setup. The
        # checkpoint, LSTM equations and hidden-state update are unchanged.
        if features.device.type == "cpu":
            with torch.backends.mkldnn.flags(enabled=False):
                output, state = self.rnn(features.reshape(1, 1, 267), self.state)
        else:
            output, state = self.rnn(features.reshape(1, 1, 267), self.state)
        prediction = self.linear2(output[0, 0])
        if not torch.isfinite(prediction).all():
            raise RuntimeError("VR produced non-finite output; tracking stopped")
        self.state = state
        return prediction
