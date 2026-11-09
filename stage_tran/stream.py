"""Bounded-memory V3 inference extracted from the research stream."""

from collections import deque

import torch

from . import config
from .contact_refiner import refine_contact_outputs
from .features import build_tran_features, contact_motion_features, MOTION_FEATURE_DIM
from .reliability import reliability_features, temporal_features
from .smpl import forward_kinematics
from .trajectory import ContactCorrection, correct_contact_velocity, decode_world_velocity
from .cuda_replay import capture_cuda_graph


class V3Stream:
    def __init__(self, model, offsets, *, fps=30.0, window_len=30, processing_device=None):
        self.model, self.offsets = model.eval(), offsets
        self.network_device = next(model.parameters()).device
        self.device = self.network_device if processing_device is None else torch.device(processing_device)
        self.fps, self.window_len = float(fps), int(window_len)
        trained = model.sequence_config
        if self.fps != float(trained["fps"]) or self.window_len != int(trained["window_len"]):
            raise ValueError("FPS/window must match the trained checkpoint (30 Hz, 30 frames)")
        if model.input_size != config.INPUT_SIZE + MOTION_FEATURE_DIM:
            raise ValueError("Expected the selected 276-feature V3 checkpoint")
        if model.inference_config.get("anchors", {}).get("enabled", False):
            raise ValueError("Offline anchors cannot run in the real-time stream")
        gru = getattr(self.model, "gru", None)
        if gru is not None:
            gru.flatten_parameters()
        self.reset()

    def reset(self):
        self.frame = -1
        self.input_history = deque(maxlen=2)
        self.features = deque(maxlen=self.window_len)
        refiner = getattr(self.model, "contact_refiner", None)
        self.raw_history = deque(maxlen=refiner.kernel_size + 1 if refiner else 2)
        self.tail = deque(maxlen=max(2, round(0.5 * self.fps) + 1))
        head = getattr(self.model, "reliability_head", None)
        self.reliability_history = deque(maxlen=head.kernel_size if head else 1)
        self.velocity_state = None
        self.previous_learned = None
        self.previous_probability = None
        self.previous_foot = None
        self.root = torch.zeros(3, dtype=torch.float64)
        if not hasattr(self, "_graph"):
            self._graph = None
            self._graph_failed = False
            self._static_window = None
            self._static_y = None

    def _begin(self, pose, acc_world):
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        acc = torch.as_tensor(acc_world, dtype=torch.float32, device=self.device).clamp(-60, 60)
        if pose.shape != (24, 3, 3) or acc.shape != (10, 3):
            raise ValueError("Expected local pose [24,3,3] and world acceleration [10,3]")
        if not torch.isfinite(pose).all() or not torch.isfinite(acc).all():
            raise ValueError("Nonfinite V3 input")
        rotation, joints = forward_kinematics(pose[None], self.offsets)
        rotation, joints = rotation[0], joints[0]
        self.frame += 1
        self.input_history.append((rotation, joints, acc.clone()))
        rotations, positions, accelerations = [
            torch.stack([item[i] for item in self.input_history]) for i in range(3)
        ]
        feet = positions[:, list(config.J_CONTACT)] - positions[:, :1]
        base = build_tran_features(R_global=rotations, joints=positions, acc_world=accelerations)[-1]
        feature = torch.cat((base, contact_motion_features(rotations[:, 0], feet, fps=self.fps)[-1]))
        self.features.append(feature)
        window = torch.stack(list(self.features))
        if len(window) < self.window_len:
            window = torch.cat((window[:1].expand(self.window_len - len(window), -1), window))
        self._ctx = {
            "current_rotation": rotation[0],
            "current_feet": feet[-1],
            "base": base,
            "ready": self.frame >= self.window_len - 1,
        }
        return window

    def _forward_one(self, window):
        runner = getattr(self, "backbone_runner", None)
        if runner is not None:
            return runner(window).to(self.device)
        window = window.to(self.network_device)
        if self.network_device.type != "cuda" or self._graph_failed:
            return self.model(window[None])["y_hat"][0, -1].to(self.device)
        if self._graph is None:
            try:
                # inference_mode tensors cannot be captured; the replay writes a normal buffer.
                with torch.inference_mode(False):
                    with torch.no_grad():
                        gru = getattr(self.model, "gru", None)
                        if gru is not None:
                            gru.flatten_parameters()
                        self._static_window = window.detach().clone()

                        def run():
                            self._static_y = self.model(self._static_window[None])["y_hat"][0, -1]

                        self._graph = capture_cuda_graph(run)
            except Exception as exc:
                self._graph_failed = True
                self._graph = None
                print(f"[V3] CUDA graph disabled: {exc}", flush=True)
                return self.model(window[None])["y_hat"][0, -1].to(self.device)
        with torch.inference_mode(False):
            with torch.no_grad():
                self._static_window.copy_(window)
                self._graph.replay()
                return self._static_y.detach().clone().to(self.device)

    def _end(self, y):
        y = y.detach().clone()
        current_rotation = self._ctx["current_rotation"]
        current_feet = self._ctx["current_feet"]
        base = self._ctx["base"]
        ready = self._ctx["ready"]
        if ready:
            self.raw_history.append((y, current_rotation, current_feet))
            raw_y, raw_rotation, raw_feet = [
                torch.stack([item[i] for item in self.raw_history]) for i in range(3)
            ]
            y = refine_contact_outputs(self.model, raw_y, raw_rotation, raw_feet, fps=self.fps)[-1]
        probability = y[4:].sigmoid()
        raw_velocity = decode_world_velocity(y[None], current_rotation[None])[0]
        learned = raw_velocity
        reliability = torch.zeros(2, device=self.device)
        if ready:
            self.tail.append((y, current_rotation, current_feet, base))
            tail_y, tail_rotation, tail_feet, tail_features = [
                torch.stack([item[i] for item in self.tail]) for i in range(4)
            ]
            prior = self.model.sequence_config.get("pre_correction")
            if prior:
                learned = correct_contact_velocity(
                    decode_world_velocity(tail_y, tail_rotation), tail_y[:, 4:].sigmoid(),
                    tail_feet, fps=self.fps, settings=ContactCorrection(**prior),
                )[-1]
            residual = getattr(self.model, "velocity_residual", None)
            if residual is not None:
                temporal = temporal_features(tail_y, tail_rotation, tail_feet, tail_features, fps=self.fps)[-1]
                delta, self.velocity_state = residual(temporal[None, None], self.velocity_state)
                learned = learned + current_rotation @ delta[0, 0]
            head = getattr(self.model, "reliability_head", None)
            if head is not None:
                self.reliability_history.append(
                    reliability_features(tail_y, tail_rotation, tail_feet, fps=self.fps)[-1]
                )
                reliability = head(torch.stack(list(self.reliability_history))[None])[0, -1].sigmoid()
        velocity = learned
        if ready and self.previous_learned is not None:
            velocity = correct_contact_velocity(
                torch.stack((self.previous_learned, learned)),
                torch.stack((self.previous_probability, probability)),
                torch.stack((self.previous_foot, current_feet)), fps=self.fps,
                settings=ContactCorrection(**self.model.inference_config.get("correction", {})),
            )[-1]
        if ready:
            self.previous_learned, self.previous_probability, self.previous_foot = learned, probability, current_feet
            # Source frame 29 is the scored origin; discard pre-warmup motion.
            if self.frame >= self.window_len:
                self.root += velocity.detach().cpu().double() / self.fps
        return {
            "frame": self.frame, "ready": ready, "translation_v3": self.root.clone(),
            "v_world": velocity.cpu(), "v_world_raw": raw_velocity.cpu(),
            "contact_prob": probability.cpu(), "zero_velocity_reliability": reliability.cpu(),
        }

    @torch.inference_mode()
    def update_batch(self, poses, accelerations):
        """Offline throughput path: batch independent windows, decode in time order.

        The backbone starts each window with zero GRU state, exactly as update().
        Contact/residual histories and root integration remain strictly sequential.
        """
        if len(poses) != len(accelerations):
            raise ValueError("Mismatched pose/acceleration counts")
        if len(poses) == 0:
            return []
        windows, contexts, frames = [], [], []
        for pose, acc in zip(poses, accelerations):
            windows.append(self._begin(pose, acc))
            contexts.append(self._ctx)
            frames.append(self.frame)
        outputs = self.model(torch.stack(windows).to(self.network_device))["y_hat"][:, -1].to(self.device)
        results = []
        for frame, context, output in zip(frames, contexts, outputs):
            self.frame, self._ctx = frame, context
            results.append(self._end(output))
        return results

    @torch.inference_mode()
    def update(self, pose, acc_world):
        window = self._begin(pose, acc_world)
        return self._end(self._forward_one(window))


@torch.inference_mode()
def update_many(streams, poses, accs):
    """One backbone forward for several streams at the same step.

    Each stream keeps its own feature window and the correction state that
    runs after the network. The GRU hidden state is not carried across
    frames, so these windows share one eval-mode module.
    """
    if not streams:
        return []
    windows = [stream._begin(pose, acc) for stream, pose, acc in zip(streams, poses, accs)]
    model = streams[0].model
    if len(streams) == 1:
        outputs = [streams[0]._forward_one(windows[0])]
    elif any(stream.model is not model for stream in streams):
        outputs = [stream._forward_one(window) for stream, window in zip(streams, windows)]
    else:
        gru = getattr(model, "gru", None)
        if gru is not None:
            with torch.inference_mode(False):
                gru.flatten_parameters()
        outputs = model(torch.stack(windows).to(streams[0].network_device))["y_hat"][:, -1]
        outputs = [y.to(stream.device) for stream, y in zip(streams, outputs)]
    return [stream._end(y) for stream, y in zip(streams, outputs)]
