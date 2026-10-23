"""Fine-tune the causal V3 root/contact network on aligned sequence data."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from stage_tran import config
from stage_tran.contact_refiner import refine_contact_outputs
from stage_tran.online_guarded import ROOT as DEPLOYMENT_ROOT
from stage_tran.trajectory import (
    ContactCorrection,
    causal_window_outputs,
    correct_contact_velocity,
    decode_world_velocity,
    integrate_velocity,
)
from ._common import file_hash, predict_sequences, seed_all, trajectory_metrics, validate_splits, write_json
from .train_v3 import _base_state, _model_from_state


class TrainingSegments(Dataset):
    def __init__(self, sequences, *, frames, samples, seed):
        self.sequences = [sequence for sequence in sequences if len(sequence["x"]) >= frames + config.WINDOW_LEN - 1]
        if not self.sequences:
            raise ValueError("No sequence is long enough for the training segment")
        self.frames, self.samples, self.seed, self.epoch = frames, samples, seed, 0
        self.events = []
        for sequence in self.sequences:
            labels = sequence["y"][:, 4:]
            changed = (labels[1:] != labels[:-1]).any(dim=-1).nonzero().flatten() + 1
            self.events.append(changed)

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        rng = torch.Generator().manual_seed(self.seed + self.epoch * 100003 + index)
        sequence_index = int(torch.randint(len(self.sequences), (), generator=rng))
        sequence = self.sequences[sequence_index]
        context = config.WINDOW_LEN - 1
        length = self.frames + context
        max_start = len(sequence["x"]) - length
        start = int(torch.randint(max_start + 1, (), generator=rng))
        events = self.events[sequence_index]
        if len(events) and torch.rand((), generator=rng) < 0.5:
            event = int(events[int(torch.randint(len(events), (), generator=rng))])
            start = min(max(event - length // 2, 0), max_start)
        output_start, end = start + context, start + length
        features = torch.cat((sequence["x"], sequence["motion_features"]), dim=-1)
        batch = {key: sequence[key][output_start:end].float() for key in (
            "y", "root_rotation", "position", "feet", "foot_velocity", "contact_weight",
        )}
        batch["x"] = features[start:end].float()
        return batch


def _displacement_loss(velocity, position, fps):
    path = torch.cat((torch.zeros_like(velocity[:, :1]), torch.cumsum(velocity[:, 1:] / fps, dim=1)), dim=1)
    losses = []
    for seconds in (1, 2, 5):
        frames = round(seconds * fps)
        if frames < velocity.shape[1]:
            estimate = path[:, frames:] - path[:, :-frames]
            target = position[:, frames:] - position[:, :-frames]
            losses.append(F.smooth_l1_loss(estimate, target, beta=0.1))
    return torch.stack(losses).mean() if losses else velocity.sum() * 0


def _loss(y_hat, batch, fps):
    target = batch["y"]
    velocity_loss = F.mse_loss(y_hat[..., :1], target[..., :1]) + F.mse_loss(y_hat[..., 1:4], target[..., 1:4])
    logits, labels = y_hat[..., 4:], target[..., 4:]
    confidence = batch["contact_weight"]
    positive = (confidence * labels).sum()
    negative = (confidence * (1 - labels)).sum()
    negative_scale = (positive / negative.clamp_min(1)).clamp(0.5, 2.0).detach()
    confidence = confidence * torch.where(labels > 0.5, 1.0, negative_scale)
    contact_loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * confidence).sum()
    contact_loss = contact_loss / confidence.sum().clamp_min(1)
    world = decode_world_velocity(y_hat, batch["root_rotation"])
    displacement = _displacement_loss(world, batch["position"], fps)
    foot_velocity = world[:, :, None] + batch["foot_velocity"]
    axis = world.new_tensor((1.0, 0.1, 1.0))
    reliable = (labels * batch["contact_weight"]).detach()
    stationary = F.smooth_l1_loss(foot_velocity, torch.zeros_like(foot_velocity), beta=0.1, reduction="none")
    stationary = (stationary * reliable[..., None] * axis).sum() / (reliable.sum() * axis.sum()).clamp_min(1)
    total = velocity_loss + 0.2 * contact_loss + displacement + 0.05 * stationary
    return {"loss": total, "velocity": velocity_loss.detach(), "contact": contact_loss.detach(),
            "displacement": displacement.detach(), "stationary": stationary.detach()}


def _validation(predictions):
    counts = np.zeros(3, dtype=np.int64)
    rows = []
    for prediction in predictions:
        sequence, start = prediction["sequence"], prediction["start"]
        probability, target = prediction["probability"], sequence["y"][start:, 4:]
        selected, truth = probability >= 0.5, target >= 0.5
        counts += np.asarray([
            int((selected & truth).sum()), int((selected & ~truth).sum()), int((~selected & truth).sum()),
        ])
        metrics = trajectory_metrics(
            prediction["velocity"], sequence["position"][start:],
            sequence["gt_velocity"][start:], sequence["fps"],
        )
        rows.append({"clip": sequence["name"], **metrics})
    tp, fp, fn = counts
    return {
        "contact_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "position_rmse_m": float(np.mean([row["position_rmse_m"] for row in rows])),
        "endpoint_error_m": float(np.mean([row["endpoint_error_m"] for row in rows])),
        "per_clip": rows,
    }


def _calibrate(predictions):
    threshold_rows = []
    for threshold in (0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
        counts = np.zeros(3, dtype=np.int64)
        for prediction in predictions:
            labels = prediction["sequence"]["y"][prediction["start"]:, 4:] >= 0.5
            selected = prediction["probability"] >= threshold
            counts += np.asarray([
                int((selected & labels).sum()), int((selected & ~labels).sum()), int((~selected & labels).sum()),
            ])
        tp, fp, fn = counts
        threshold_rows.append({"threshold": threshold, "f1": float(2 * tp / max(2 * tp + fp + fn, 1))})
    best_contact = max(threshold_rows, key=lambda row: row["f1"])
    trials = []
    for threshold in (0.6, 0.7, 0.8):
        for horizontal in (0.0, 0.5, 1.0):
            for vertical in (0.0, 0.1, 0.3):
                settings = ContactCorrection(threshold, horizontal, vertical)
                errors = []
                for prediction in predictions:
                    sequence, start = prediction["sequence"], prediction["start"]
                    velocity = correct_contact_velocity(
                        prediction["velocity"], prediction["probability"], sequence["feet"][start:],
                        fps=sequence["fps"], settings=settings,
                    )
                    target = sequence["position"][start:]
                    error = integrate_velocity(velocity, fps=sequence["fps"]) - (target - target[:1])
                    errors.append(float(error.square().sum(-1).mean().sqrt()))
                trials.append({"settings": settings.__dict__, "position_rmse_m": float(np.mean(errors))})
    correction = min(trials, key=lambda row: row["position_rmse_m"])
    return {"contact_threshold": best_contact["threshold"], "contact_grid": threshold_rows,
            "correction": correction["settings"], "correction_validation_rmse_m": correction["position_rmse_m"],
            "correction_grid": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--window-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new output directory for each training run")
    if args.output_dir.resolve() == (DEPLOYMENT_ROOT / "weights").resolve():
        raise ValueError("Training output must not point at the deployed weights directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    seed_all(args.seed)
    data = torch.load(args.sequence_cache, map_location="cpu", weights_only=False)
    validate_splits(data)
    state = _base_state(args.checkpoint)
    model = _model_from_state(state, args.device)
    model.sequence_config = {**model.sequence_config,
                             "pre_correction": model.sequence_config.get("pre_correction")}
    segment_frames = round(5 * config.FPS) + 1
    dataset = TrainingSegments(data["train"], frames=segment_frames, samples=args.samples_per_epoch, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    initial = _validation(predict_sequences(model, data["validation"], args.device))
    initial_error = max(1 - initial["contact_f1"], 0.05)
    best_score = float("inf")
    history = []
    write_json(args.output_dir / "run_config.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint_sha256": file_hash(args.checkpoint),
        "sequence_cache_sha256": file_hash(args.sequence_cache),
        "objective": "velocity + 0.2 contact + 1.0 displacement(1/2/5s) + 0.05 stationary",
        "validation_initial": initial,
        "test_used": False,
    })
    for epoch in range(args.epochs + 1):
        started = time.monotonic()
        averages = {}
        if epoch:
            model.train()
            dataset.epoch = epoch
            count = 0
            for batch in loader:
                batch = {key: value.to(args.device) for key, value in batch.items()}
                y_hat = causal_window_outputs(model, batch["x"], batch_size=args.window_batch_size)
                y_hat = torch.stack([
                    refine_contact_outputs(
                        model, y_hat[index], batch["root_rotation"][index],
                        batch["feet"][index], fps=config.FPS,
                    )
                    for index in range(len(y_hat))
                ])
                losses = _loss(y_hat, batch, config.FPS)
                if not bool(torch.isfinite(losses["loss"])):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                count += 1
                for key, value in losses.items():
                    averages[key] = averages.get(key, 0.0) + float(value.detach())
            scheduler.step()
            averages = {key: value / max(count, 1) for key, value in averages.items()}
        model.eval()
        predictions = predict_sequences(model, data["validation"], args.device)
        validation = _validation(predictions)
        score = 0.5 * (
            validation["position_rmse_m"] / max(initial["position_rmse_m"], 1e-6)
            + (1 - validation["contact_f1"]) / initial_error
        )
        row = {"epoch": epoch, "seconds": time.monotonic() - started,
               "training": averages, "validation": {key: value for key, value in validation.items() if key != "per_clip"},
               "selection_score": score}
        history.append(row)
        if score < best_score:
            best_score = score
            candidate = {**state, "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                         "epoch": epoch, "validation": validation, "selection_score": score,
                         "protocol": {"fps": config.FPS, "window_len": config.WINDOW_LEN,
                                      "validation_only_selection": True, "test_used": False}}
            torch.save(candidate, args.output_dir / "best.pth")
        write_json(args.output_dir / "history.json", history)
        print(f"[backbone] epoch={epoch} score={score:.5f} RMSE={validation['position_rmse_m']:.5f} F1={validation['contact_f1']:.4f}", flush=True)
    selected = torch.load(args.output_dir / "best.pth", map_location="cpu", weights_only=False)
    model = _model_from_state(selected, args.device)
    calibration = _calibrate(predict_sequences(model, data["validation"], args.device))
    selected["inference"] = {"contact_threshold": calibration["contact_threshold"],
                             "correction": calibration["correction"], "anchors": {"enabled": False}}
    torch.save(selected, args.output_dir / "best.pth")
    write_json(args.output_dir / "calibration.json", calibration)
    print(f"[selected] epoch={selected['epoch']} validation RMSE={selected['validation']['position_rmse_m']:.5f} m", flush=True)


if __name__ == "__main__":
    main()
