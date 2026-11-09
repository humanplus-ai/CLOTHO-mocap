"""Bounded-memory V3 inference extracted from the research stream."""

from collections import deque

import torch

from . import config
from .contact_refiner import refine_contact_outputs
from .features import build_tran_features, contact_motion_features, MOTION_FEATURE_DIM
from .reliability import reliability_features, temporal_features
from .smpl import forward_kinematics
from .trajectory import ContactCorrection, correct_contact_velocity, decode_world_velocity, select_foot_contacts


class V3Stream:
    def __init__(self, model, offsets, *, fps=30.0, window_len=30):
        self.model, self.offsets = model.eval(), offsets
        self.device = next(model.parameters()).device
        self.fps, self.window_len = float(fps), int(window_len)
        trained = model.sequence_config
        if self.fps != float(trained["fps"]) or self.window_len != int(trained["window_len"]):
            raise ValueError("FPS/window must match the trained checkpoint (30 Hz, 30 frames)")
        if model.input_size != config.INPUT_SIZE + MOTION_FEATURE_DIM:
            raise ValueError("Expected the selected 276-feature V3 checkpoint")
        if model.inference_config.get("anchors", {}).get("enabled", False):
            raise ValueError("Offline anchors cannot run in the real-time stream")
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

    @torch.inference_mode()
    def update(self, pose, acc_world):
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
        y = self.model(window[None])["y_hat"][0, -1]
        current_rotation, current_feet = rotation[0], feet[-1]
        ready = self.frame >= self.window_len - 1
        if ready:
            self.raw_history.append((y, current_rotation, current_feet))
            raw_y, raw_rotation, raw_feet = [
                torch.stack([item[i] for item in self.raw_history]) for i in range(3)
            ]
            y = refine_contact_outputs(self.model, raw_y, raw_rotation, raw_feet, fps=self.fps)[-1]
        probability = y[self.model.contact_slice].sigmoid()
        foot_probability = select_foot_contacts(probability)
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
                    decode_world_velocity(tail_y, tail_rotation),
                    select_foot_contacts(tail_y[:, self.model.contact_slice].sigmoid()),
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
                torch.stack((self.previous_probability, foot_probability)),
                torch.stack((self.previous_foot, current_feet)), fps=self.fps,
                settings=ContactCorrection(**self.model.inference_config.get("correction", {})),
            )[-1]
        if ready:
            self.previous_learned, self.previous_probability, self.previous_foot = learned, foot_probability, current_feet
            # Source frame 29 is the scored origin; discard pre-warmup motion.
            if self.frame >= self.window_len:
                self.root += velocity.detach().cpu().double() / self.fps
        return {
            "frame": self.frame, "ready": ready, "translation_v3": self.root.clone(),
            "v_world": velocity.cpu(), "v_world_raw": raw_velocity.cpu(),
            "contact_prob": probability.cpu(), "stationary_prob": probability.cpu(),
            "foot_contact_prob": foot_probability.cpu(),
            "stationary_joints": self.model.stationary_joints,
            "zero_velocity_reliability": reliability.cpu(),
        }
