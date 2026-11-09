"""CPU ONNX adapters shared by the live and debug FGP/LIP entry points.

Only neural forwards change: the callers retain IMU packing, Euler sampling,
sliding windows, smoothing, outage handling, translation and physics.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_ONNX_DIR = ROOT / "models" / "onnx_s1"
STATE_NAMES = ("h_s1", "c_s1", "h_s2", "c_s2")
# FGP is the large window network; a single thread underuses desktop CPUs.
# Cap the default: using every logical core can regress latency on hybrid CPUs.
DEFAULT_ONNX_THREADS = min(12, os.cpu_count() or 1)


def add_inference_arguments(parser, *, include_device=False):
    parser.add_argument("--gp-onnx-dir", type=Path, default=None, help="Optional separate GP package override; defaults to --onnx-dir")
    parser.add_argument("--gp-onnx-threads", type=int, default=1, help="GP ONNX CPU threads (0: runtime default)")
    parser.add_argument("--backend", choices=("onnx",), default="onnx",
                        help="FGP/LIP/GP on ONNX Runtime CPU (deployment bundle)")
    if include_device:
        parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR,
                        help="Bundle produced by export_online_onnx.py")
    parser.add_argument("--onnx-threads", type=int, default=DEFAULT_ONNX_THREADS,
                        help=f"ONNX intra-op CPU threads (default: {DEFAULT_ONNX_THREADS}, capped at 12); "
                             "0 uses the runtime default, 1 forces single-thread inference")
    parser.add_argument("--stage-tran-onnx-threads", type=int, default=None,
                        help="Override StageTran ONNX threads; default uses the exported bundle setting")


def inference_device(args):
    if getattr(args, "gp_onnx_threads", 1) < 0:
        raise ValueError("GP ONNX threads must be nonnegative")
    if args.onnx_threads < 0:
        raise ValueError("--onnx-threads must be nonnegative")
    if args.stage_tran_onnx_threads is not None and args.stage_tran_onnx_threads < 0:
        raise ValueError("--stage-tran-onnx-threads must be nonnegative")
    if args.backend == "onnx":
        if args.device == "cuda":
            raise ValueError("The ONNX backend is CPU-only; use --device cpu or auto")
        return torch.device("cpu")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; use --device cpu")
    return torch.device(selected)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_array(value):
    if value.device.type != "cpu":
        raise ValueError("ONNX CPU inference received a non-CPU tensor")
    return np.ascontiguousarray(value.detach().numpy(), dtype=np.float32)


def cpu_session(path, threads=1):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX inference requires: python -m pip install onnxruntime") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class OnnxFlowModel:
    """Residual forward with the same signature as IMUCanonicalization."""

    def __init__(self, session, window_size, latest_only=False):
        self.session = session
        self.window_size = window_size
        self.latest_only = latest_only

    def __call__(self, x_t_9, x_n_9, vis_ids, mem_pad_mask=None):
        expected = (1, self.window_size, 10, 9)
        if tuple(x_t_9.shape) != expected or tuple(x_n_9.shape) != expected:
            raise ValueError(f"ONNX FGP requires shape {expected}")
        if not torch.equal(vis_ids.cpu(), torch.arange(10).view(1, 10)):
            raise ValueError("ONNX FGP requires all 10 IMUs in model order")
        if mem_pad_mask is not None and bool(mem_pad_mask.any()):
            raise ValueError("ONNX FGP expects a full, unpadded window")
        output = self.session.run(["residual"], {"x_t": cpu_array(x_t_9), "x_cond": cpu_array(x_n_9)})[0]
        expected_output = (1, 1 if self.latest_only else self.window_size, 10, 9)
        if tuple(output.shape) != expected_output:
            raise ValueError(f"ONNX FGP output shape mismatch: expected {expected_output}, got {output.shape}")
        return torch.from_numpy(output)


class OnnxLipRunner:
    """Explicit recurrent state: advance once per forward; reset to trained h0/c0."""

    def __init__(self, session, initial_states):
        self.session = session
        self.initial_states = {name: np.array(initial_states[name], dtype=np.float32, copy=True)
                               for name in STATE_NAMES}
        self.reset()

    def reset(self):
        self.states = {name: value.copy() for name, value in self.initial_states.items()}

    def forward(self, x):
        if tuple(x.shape) != (1, 1, 90):
            raise ValueError("ONNX LIP requires one frame with shape [1,1,90]")
        output = self.session.run(["pose_r6d", *(name + "_out" for name in STATE_NAMES)],
                                  {"imu": cpu_array(x), **self.states})
        self.states = dict(zip(STATE_NAMES, output[1:]))
        return torch.from_numpy(output[0])


class OnnxBundle:
    def __init__(self, directory, *, model_size=None, cano_checkpoint=None, lip_checkpoint=None, threads=1, window_size=30):
        self.directory = Path(directory)
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"ONNX bundle missing: {manifest_path}. Run python export_online_onnx.py first")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format_version") not in (1, 2):
            raise ValueError("Unsupported ONNX bundle version; re-export the models")
        if self.manifest.get("cano_output") == "latest" and self.manifest["format_version"] != 2:
            raise ValueError("Latest-frame ONNX FGP requires bundle format version 2")
        self.model_size = self.manifest.get("model_size")
        from cano_model_config import CANO_SIZE_PRESETS
        if self.model_size not in CANO_SIZE_PRESETS:
            raise ValueError("Unsupported ONNX model size in manifest")
        self.checkpoint_hashes = {key: self.manifest["checkpoints"][key]["sha256"] for key in ("cano", "lip")}
        if (model_size is not None and self.model_size != model_size) or self.manifest.get("window_size") != window_size:
            raise ValueError("ONNX bundle model size/window does not match this run; re-export or select the matching bundle")
        for key, checkpoint in (("cano", cano_checkpoint), ("lip", lip_checkpoint)):
            if checkpoint is not None and sha256(checkpoint) != self.manifest["checkpoints"][key]["sha256"]:
                raise ValueError(f"ONNX {key} checkpoint mismatch; re-export for the selected checkpoint")
        for name, expected in self.manifest["files"].items():
            if sha256(self.directory / name) != expected:
                raise ValueError(f"ONNX bundle checksum mismatch: {name}; re-export the models")
        self.threads = threads
        self.window_size = window_size
        print(f"[Inference] ONNX Runtime CPU, threads={threads}, bundle={self.directory}", flush=True)

    def flow_model(self):
        output = self.manifest.get("cano_output", "full")
        if output not in ("full", "latest"):
            raise ValueError("Unsupported ONNX FGP output contract")
        return OnnxFlowModel(cpu_session(self.directory / "cano.onnx", self.threads), self.window_size,
                             latest_only=output == "latest")

    def lip_runner(self):
        with np.load(self.directory / "lip_initial_states.npz", allow_pickle=False) as states:
            return OnnxLipRunner(cpu_session(self.directory / "lip.onnx", self.threads), states)

    def configure_stage_tran(self, session, threads=None):
        """Replace only StageTran's window backbone; keep its correction state."""
        metadata = self.manifest.get("stage_tran")
        if metadata is None:
            return
        from stage_tran.onnx_backbone import OnnxStageBackbone
        checkpoint = ROOT / "stage_tran" / session.config["base_checkpoint"]
        if sha256(checkpoint) != metadata["checkpoint_sha256"]:
            raise ValueError("ONNX StageTran checkpoint mismatch; re-export the bundle")
        stage = session.stage
        if stage.network_device.type != "cpu" or stage.window_len != metadata["window_len"]:
            raise ValueError("ONNX StageTran requires matching CPU/window settings")
        if stage.model.input_size != metadata["input_size"]:
            raise ValueError("ONNX StageTran feature size mismatch")
        # Keep this separate from FGP's larger pool: the GRU needs fewer workers.
        threads = metadata.get("threads", 1) if threads is None else threads
        stage.backbone_runner = OnnxStageBackbone.from_file(
            self.directory / "stage_tran.onnx", input_size=metadata["input_size"],
            window_len=stage.window_len, threads=threads)
        print(f"[StageTran] ONNX FP32 backbone, threads={threads}, zero GRU state per window", flush=True)
