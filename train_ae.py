"""
IMU autoencoder pretraining (submission_release, single-GPU).

Run:
  cd submission_release
  python train_ae.py
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import train_config
from imu_cache_dataset import MaskedIMUCacheDataset
from neural_backbone import MaskedIMUAutoEncoder


@dataclass
class AETrainConfig:
    cache_paths: List[str]
    window_len: int = 30
    stride: int = 15
    batch_size: int = 256
    num_workers: int = 16
    accum_steps: int = 1
    weight_decay: float = 1e-4
    epochs: int = 30
    warmup_epochs: int = 10
    min_lr: float = 1e-5
    d_model: int = 384
    nhead: int = 8
    enc_layers: int = 4
    dec_layers: int = 1
    dropout: float = 0.1
    lambda_visible: float = 0.1
    grad_clip: float = 1.0
    save_dir: str = "checkpoints/encoder_pretrain"
    save_every: int = 1
    save_best: bool = True
    best_name: str = "imu_ae_best.pth"
    last_name: str = "imu_ae_last.pth"
    mid_name: str = "imu_ae_mid.pth"
    resume: bool = False
    resume_path: Optional[str] = None
    use_amp: bool = True
    save_every_steps: int = 200
    val_samples: int = 8192
    val_batch_size: int = 32
    val_interval: int = 5
    frame_mask_ratio: float = 0.1
    frame_mask_contiguous: bool = False
    apply_frame_mask_in_val: bool = False
    base_lr: float = 1e-4
    base_batch: int = 64
    lr_max: float = 3e-4
    scale_with_accum: bool = True
    use_cosine_lr: bool = False
    log_path: Optional[str] = None
    resume_log: bool = False
    skip_if_loss_gt: float = 5.0
    skip_if_grad_norm_gt: float = 50.0
    nan_inf_guard: bool = True
    lambda_phys: float = 0.05
    use_z_loss: bool = False
    cache_keep_ratio: float = 0.7
    cache_keep_seed: int = 2025


def _jsonl_has_meta(log_path: str) -> bool:
    if not log_path or not os.path.isfile(log_path):
        return False
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if json.loads(line).get("type") == "meta":
                    return True
    except Exception:
        return False
    return False


def write_meta_if_needed(log_path: str, ae_model: nn.Module, ds, cfg: AETrainConfig):
    if log_path is None:
        return
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    if cfg.resume_log and _jsonl_has_meta(log_path):
        print(f"[log] resume_log=True, append to: {log_path}")
        return

    total_params = sum(p.numel() for p in ae_model.parameters())
    trainable_params = sum(p.numel() for p in ae_model.parameters() if p.requires_grad)
    window_len = getattr(ds, "window_len", None)
    meta = {
        "type": "meta",
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "time": datetime.now().isoformat(),
        "model_class": ae_model.__class__.__name__,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "train_cfg": {k: v for k, v in asdict(cfg).items() if k != "log_path"},
        "dataset": {
            "len": len(ds),
            "cache_paths": getattr(ds, "cache_paths", None),
            "window_len": window_len,
            "stride": getattr(ds, "stride", None),
            "C": getattr(ds, "C", None),
            "K": getattr(ds, "K", None),
        },
        "effective_batch": cfg.batch_size * cfg.accum_steps,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[log] wrote meta to: {log_path}")


def log_epoch(log_path: str, epoch: int, avg_loss: float, global_step: int, extra=None):
    if log_path is None:
        return
    rec = {
        "type": "epoch",
        "time": datetime.now().isoformat(),
        "epoch": int(epoch),
        "avg_loss": float(avg_loss),
        "global_step": int(global_step),
    }
    if extra:
        rec.update(extra)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def collate_fn(batch):
    x_vis = torch.stack([b[0] for b in batch], dim=0)
    x_full = torch.stack([b[1] for b in batch], dim=0)
    vis_ids = torch.stack([b[2] for b in batch], dim=0)
    msm = torch.stack([b[3] for b in batch], dim=0)
    return x_vis, x_full, vis_ids, msm


def reconstruction_loss(pred_full, x_full, masked_sensor_mask, lambda_visible=0.1, eps=1e-8):
    m = masked_sensor_mask[:, None, :, None]
    v = (1.0 - masked_sensor_mask)[:, None, :, None]
    if m.sum().item() > 0:
        loss_m = (((pred_full - x_full) ** 2) * m).sum() / (m.sum() * pred_full.shape[1] * pred_full.shape[-1] + eps)
    else:
        loss_m = pred_full.new_tensor(0.0)
    if v.sum().item() > 0:
        loss_v = (((pred_full - x_full) ** 2) * v).sum() / (v.sum() * pred_full.shape[1] * pred_full.shape[-1] + eps)
    else:
        loss_v = pred_full.new_tensor(0.0)
    return loss_m + lambda_visible * loss_v


def apply_frame_mask(x_vis: torch.Tensor, ratio: float, contiguous: bool = True):
    if ratio is None or ratio <= 0:
        return x_vis, None
    B, T, _, _ = x_vis.shape
    n_mask = max(1, min(T, int(round(T * float(ratio)))))
    frame_mask = torch.zeros((B, T), dtype=torch.bool, device=x_vis.device)
    if contiguous:
        start = torch.randint(low=0, high=T - n_mask + 1, size=(B,), device=x_vis.device)
        for b in range(B):
            s = int(start[b].item())
            frame_mask[b, s : s + n_mask] = True
    else:
        rand = torch.rand((B, T), device=x_vis.device)
        idx = rand.argsort(dim=1)[:, :n_mask]
        frame_mask.scatter_(1, idx, True)
    return x_vis.masked_fill(frame_mask[:, :, None, None], 0.0), frame_mask


def get_scaled_lr(cfg: AETrainConfig) -> float:
    eff = cfg.batch_size
    if cfg.scale_with_accum:
        eff *= cfg.accum_steps
    return min(cfg.base_lr * (eff / float(cfg.base_batch)), cfg.lr_max)


def get_epoch_lr(epoch: int, cfg: AETrainConfig) -> float:
    base_lr = get_scaled_lr(cfg)
    warmup = max(1, cfg.warmup_epochs)
    if epoch <= warmup:
        return base_lr * epoch / warmup
    if not cfg.use_cosine_lr:
        return base_lr
    t = (epoch - warmup) / max(1, (cfg.epochs - warmup))
    t = min(max(t, 0.0), 1.0)
    return cfg.min_lr + 0.5 * (base_lr - cfg.min_lr) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def run_validation(ae_model, val_loader, device, cfg: AETrainConfig):
    if val_loader is None:
        return None
    ae_model.eval()
    total_loss, n_batches = 0.0, 0
    for x_vis, x_full, vis_ids, msm in val_loader:
        x_vis = x_vis.to(device, non_blocking=True)
        x_full = x_full.to(device, non_blocking=True)
        vis_ids = vis_ids.to(device, non_blocking=True)
        msm = msm.to(device, non_blocking=True)
        if cfg.apply_frame_mask_in_val:
            x_vis, _ = apply_frame_mask(x_vis, cfg.frame_mask_ratio, cfg.frame_mask_contiguous)
        pred_full = ae_model(x_vis, vis_ids, mem_pad_mask=None)
        loss = reconstruction_loss(pred_full, x_full, msm, lambda_visible=cfg.lambda_visible)
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            n_batches += 1
    return total_loss / max(1, n_batches)


def build_ae_config() -> AETrainConfig:
    return AETrainConfig(
        cache_paths=list(train_config.AE_CACHE_PATHS),
        window_len=train_config.AE_WINDOW_LEN,
        stride=train_config.AE_STRIDE,
        batch_size=train_config.AE_BATCH_SIZE,
        num_workers=train_config.AE_NUM_WORKERS,
        accum_steps=train_config.AE_ACCUM_STEPS,
        weight_decay=train_config.AE_WEIGHT_DECAY,
        epochs=train_config.AE_EPOCHS,
        warmup_epochs=train_config.AE_WARMUP_EPOCHS,
        min_lr=train_config.AE_MIN_LR,
        d_model=train_config.AE_D_MODEL,
        nhead=train_config.AE_NHEAD,
        enc_layers=train_config.AE_ENC_LAYERS,
        dec_layers=train_config.AE_DEC_LAYERS,
        dropout=train_config.AE_DROPOUT,
        lambda_visible=train_config.AE_LAMBDA_VISIBLE,
        grad_clip=train_config.AE_GRAD_CLIP,
        save_dir=train_config.AE_SAVE_DIR,
        save_every=train_config.AE_SAVE_EVERY,
        save_best=train_config.AE_SAVE_BEST,
        best_name=train_config.AE_BEST_NAME,
        last_name=train_config.AE_LAST_NAME,
        mid_name=train_config.AE_MID_NAME,
        resume=train_config.AE_RESUME,
        resume_path=train_config.AE_RESUME_PATH,
        use_amp=train_config.AE_USE_AMP,
        save_every_steps=train_config.AE_SAVE_EVERY_STEPS,
        val_samples=train_config.AE_VAL_SAMPLES,
        val_batch_size=train_config.AE_VAL_BATCH_SIZE,
        val_interval=train_config.AE_VAL_INTERVAL,
        frame_mask_ratio=train_config.AE_FRAME_MASK_RATIO,
        frame_mask_contiguous=train_config.AE_FRAME_MASK_CONTIGUOUS,
        apply_frame_mask_in_val=train_config.AE_APPLY_FRAME_MASK_IN_VAL,
        base_lr=train_config.AE_BASE_LR,
        base_batch=train_config.AE_BASE_BATCH,
        lr_max=train_config.AE_LR_MAX,
        scale_with_accum=train_config.AE_SCALE_WITH_ACCUM,
        use_cosine_lr=train_config.AE_USE_COSINE_LR,
        log_path=train_config.AE_LOG_PATH,
        resume_log=train_config.AE_RESUME_LOG,
        skip_if_loss_gt=train_config.AE_SKIP_IF_LOSS_GT,
        skip_if_grad_norm_gt=train_config.AE_SKIP_IF_GRAD_NORM_GT,
        nan_inf_guard=train_config.AE_NAN_INF_GUARD,
        lambda_phys=train_config.AE_LAMBDA_PHYS,
        use_z_loss=train_config.AE_USE_Z_LOSS,
        cache_keep_ratio=train_config.AE_CACHE_KEEP_RATIO,
        cache_keep_seed=train_config.AE_CACHE_KEEP_SEED,
    )


def train_ae(cfg: AETrainConfig):
    if not torch.cuda.is_available():
        raise RuntimeError("train_ae.py requires CUDA (single-GPU).")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(0)

    ds = MaskedIMUCacheDataset(
        cache_paths=cfg.cache_paths,
        window_len=cfg.window_len,
        stride=cfg.stride,
        subsample_seed=2025,
        cache_keep_ratio=cfg.cache_keep_ratio,
        cache_keep_seed=cfg.cache_keep_seed,
    )
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
    )

    n_val = min(len(ds), cfg.val_samples)
    val_indices = random.Random(12345).sample(range(len(ds)), k=n_val)
    val_dl = DataLoader(
        Subset(ds, val_indices),
        batch_size=cfg.val_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    feat_dim = ds.C
    ae_model = MaskedIMUAutoEncoder(
        feat_dim=feat_dim,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        enc_layers=cfg.enc_layers,
        dec_layers=cfg.dec_layers,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(ae_model.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    os.makedirs(cfg.save_dir, exist_ok=True)
    if cfg.log_path is None:
        cfg.log_path = os.path.join(cfg.save_dir, f"{train_config.AE_LOG_NAME}.jsonl")
    write_meta_if_needed(cfg.log_path, ae_model, ds, cfg)

    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    resume_step_in_epoch = 0
    best_path = os.path.join(cfg.save_dir, cfg.best_name)
    last_path = os.path.join(cfg.save_dir, cfg.last_name)

    if cfg.resume:
        resume_path = cfg.resume_path or last_path
        if os.path.isfile(resume_path):
            ckpt = torch.load(resume_path, map_location=device)
            ae_model.load_state_dict(ckpt["model"])
            if "opt" in ckpt:
                opt.load_state_dict(ckpt["opt"])
            if "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            ckpt_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("global_step", 0))
            best_val = float(ckpt.get("best_val", best_val))
            resume_step_in_epoch = int(ckpt.get("step_in_epoch", 0))
            start_epoch = ckpt_epoch if resume_step_in_epoch > 0 else ckpt_epoch + 1
            print(
                f"[resume] {resume_path} epoch={ckpt_epoch} start={start_epoch} "
                f"step_in_epoch={resume_step_in_epoch} best_val={best_val:.6f}"
            )
        else:
            print(f"[resume] not found: {resume_path}, train from scratch.")

    for ep in range(start_epoch, cfg.epochs + 1):
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(ep)
        ae_model.train()

        cur_lr = get_epoch_lr(ep, cfg)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        running = running_recon = running_phys = 0.0
        n_steps = step_in_epoch = 0
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(dl, desc=f"[AE] Ep {ep}/{cfg.epochs} lr={cur_lr:.2e}")

        for it, (x_vis, x_full, vis_ids, msm) in enumerate(pbar):
            do_step = (it + 1) % cfg.accum_steps == 0
            if cfg.resume and ep == start_epoch and resume_step_in_epoch > 0:
                if do_step and step_in_epoch < resume_step_in_epoch:
                    opt.zero_grad(set_to_none=True)
                    step_in_epoch += 1
                    continue
                if (not do_step) and step_in_epoch < resume_step_in_epoch:
                    continue

            x_vis = x_vis.to(device, non_blocking=True)
            x_full = x_full.to(device, non_blocking=True)
            vis_ids = vis_ids.to(device, non_blocking=True)
            msm = msm.to(device, non_blocking=True)
            x_vis, _ = apply_frame_mask(x_vis, cfg.frame_mask_ratio, cfg.frame_mask_contiguous)

            with torch.cuda.amp.autocast(enabled=cfg.use_amp, dtype=torch.float16):
                if cfg.use_z_loss:
                    pred_full, z_vis = ae_model(x_vis, vis_ids, mem_pad_mask=None, return_latent=True)
                    B, T, K, C = x_full.shape
                    full_vis_ids = torch.arange(K, device=device).long().unsqueeze(0).expand(B, -1)
                    _, z_full = ae_model(x_full, full_vis_ids, mem_pad_mask=None, return_latent=True)
                    loss_recon = reconstruction_loss(pred_full, x_full, msm, lambda_visible=cfg.lambda_visible)
                    loss_phys = (z_vis - z_full).pow(2).mean()
                    loss = loss_recon + cfg.lambda_phys * loss_phys
                else:
                    pred_full = ae_model(x_vis, vis_ids, mem_pad_mask=None)
                    loss_recon = reconstruction_loss(pred_full, x_full, msm, lambda_visible=cfg.lambda_visible)
                    loss_phys = None
                    loss = loss_recon

            loss_recon_val = float(loss_recon.detach().item())
            loss_phys_val = float(loss_phys.detach().item()) if loss_phys is not None else 0.0

            if cfg.nan_inf_guard and ((not torch.isfinite(loss)) or loss.item() > cfg.skip_if_loss_gt):
                print(f"\n[SKIP] ep={ep} it={it} bad loss={float(loss.item())}")
                opt.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss / cfg.accum_steps).backward()

            if do_step:
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(ae_model.parameters(), max_norm=1e9)
                if cfg.nan_inf_guard and (
                    (not torch.isfinite(grad_norm)) or grad_norm > cfg.skip_if_grad_norm_gt
                ):
                    print(f"\n[SKIP] ep={ep} it={it} bad grad_norm={float(grad_norm)}")
                    opt.zero_grad(set_to_none=True)
                    scaler.update()
                    continue
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(ae_model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step_in_epoch += 1

                if cfg.save_every_steps > 0 and step_in_epoch % cfg.save_every_steps == 0:
                    mid_path = os.path.join(cfg.save_dir, cfg.mid_name)
                    torch.save(
                        {
                            "model": ae_model.state_dict(),
                            "opt": opt.state_dict(),
                            "scaler": scaler.state_dict(),
                            "epoch": ep,
                            "global_step": global_step,
                            "step_in_epoch": step_in_epoch,
                            "feat_dim": feat_dim,
                            "K": ds.K,
                            "cfg": {k: v for k, v in asdict(cfg).items() if k != "log_path"},
                            "best_val": float(best_val),
                        },
                        mid_path,
                    )

            running += float(loss.item())
            running_recon += loss_recon_val
            running_phys += loss_phys_val
            n_steps += 1
            global_step += 1
            pbar.set_postfix(
                avg=f"{running / max(1, n_steps):.6f}",
                recon=f"{running_recon / max(1, n_steps):.6f}",
                phys=f"{running_phys / max(1, n_steps):.6f}",
            )

        avg = running / max(1, n_steps)
        avg_recon = running_recon / max(1, n_steps)
        avg_phys = running_phys / max(1, n_steps)

        val_loss = None
        if ep % cfg.val_interval == 0:
            val_loss = run_validation(ae_model, val_dl, device, cfg)
            print(f"[Epoch {ep}] avg={avg:.6f} recon={avg_recon:.6f} phys={avg_phys:.6f} | val={val_loss:.6f}")
        else:
            print(f"[Epoch {ep}] avg={avg:.6f} recon={avg_recon:.6f} phys={avg_phys:.6f}")

        log_epoch(
            cfg.log_path,
            ep,
            avg,
            global_step,
            extra={"lr": cur_lr, "avg_recon": avg_recon, "avg_phys": avg_phys, **(
                {"val_loss": val_loss} if val_loss is not None else {}
            )},
        )

        ckpt_last = {
            "model": ae_model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": ep,
            "global_step": global_step,
            "feat_dim": feat_dim,
            "K": ds.K,
            "cfg": {k: v for k, v in asdict(cfg).items() if k != "log_path"},
            "best_val": float(best_val),
        }
        torch.save(ckpt_last, last_path)

        if cfg.save_every > 0 and ((ep % cfg.save_every == 0) or ep == cfg.epochs):
            save_path = os.path.join(cfg.save_dir, f"imu_ae_ep{ep}.pth")
            torch.save(ckpt_last, save_path)
            print(f"[Save] {save_path}")

        if cfg.save_best and val_loss is not None and val_loss < best_val:
            best_val = float(val_loss)
            ckpt_best = dict(ckpt_last)
            ckpt_best["best_val"] = best_val
            torch.save(ckpt_best, best_path)
            print(f"[Best] val={best_val:.6f} -> {best_path}")

    return ae_model


if __name__ == "__main__":
    train_ae(build_ae_config())
