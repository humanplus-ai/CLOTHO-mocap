"""
IMU canonicalization training entry for submission_release.

Single GPU:
  cd submission_release
  python train_cano.py

Multi GPU:
  torchrun --nproc_per_node=N train_cano.py
  (set train_config.CANO_USE_DDP = True)
"""
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import train_config
from imu_cache_dataset import MaskedIMUCacheDatasetRandomMode
from neural_backbone import (
    IMUCanonicalization,
    IMUCanonicalizationNoCondTokNoAdaLN,
    IMUCanonicalizationNoEncoder,
    MaskedIMUAutoEncoder,
)


class ValPlateauLRScheduler:
    def __init__(
        self,
        factor=0.5,
        min_lr_enc=1e-6,
        min_lr_head=1e-5,
        patience=3,
        threshold=0.01,
        cooldown=2,
        start_epoch=10,
    ):
        self.factor = factor
        self.min_lr_enc = min_lr_enc
        self.min_lr_head = min_lr_head
        self.patience = patience
        self.threshold = threshold
        self.cooldown = cooldown
        self.start_epoch = start_epoch
        self.best = float("inf")
        self.bad_count = 0
        self.cooldown_left = 0

    def step(self, epoch, val_loss, cur_lr_enc, cur_lr_head):
        if epoch < self.start_epoch or val_loss is None:
            return False, cur_lr_enc, cur_lr_head
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return False, cur_lr_enc, cur_lr_head
        if val_loss < self.best * (1.0 - self.threshold):
            self.best = val_loss
            self.bad_count = 0
            return False, cur_lr_enc, cur_lr_head
        self.bad_count += 1
        if self.bad_count >= self.patience:
            new_lr_enc = max(self.min_lr_enc, cur_lr_enc * self.factor)
            new_lr_head = max(self.min_lr_head, cur_lr_head * self.factor)
            self.bad_count = 0
            self.cooldown_left = self.cooldown
            return True, new_lr_enc, new_lr_head
        return False, cur_lr_enc, cur_lr_head

    def state_dict(self):
        return {
            "best": float(self.best),
            "bad_count": int(self.bad_count),
            "cooldown_left": int(self.cooldown_left),
        }

    def load_state_dict(self, state):
        if state is None:
            return
        self.best = float(state.get("best", self.best))
        self.bad_count = int(state.get("bad_count", self.bad_count))
        self.cooldown_left = int(state.get("cooldown_left", self.cooldown_left))


def ddp_init():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def is_main(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def set_seed(seed: int = 42):
    print(f"[Seed] set seed = {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def collate_fn_random(batch):
    x_vis = torch.stack([b[0] for b in batch], dim=0)
    x_full = torch.stack([b[1] for b in batch], dim=0)
    vis_ids = torch.stack([b[2] for b in batch], dim=0)
    pad_mask = torch.stack([b[3] for b in batch], dim=0)
    msm = torch.stack([b[4] for b in batch], dim=0)
    gidx = torch.tensor([b[5] for b in batch], dtype=torch.long)
    return x_vis, x_full, vis_ids, pad_mask, msm, gidx


def create_run_log(save_dir, run_name, model, ds, train_cfg, ae_path: str = ""):
    os.makedirs(save_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(save_dir, f"{run_name}_{run_id}.jsonl")
    meta = {
        "type": "meta",
        "run_id": run_id,
        "time": datetime.now().isoformat(),
        "model_class": model.__class__.__name__,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "train_cfg": train_cfg,
        "ae_path": ae_path,
        "dataset": {
            "len": len(ds),
            "cache_paths": getattr(ds, "cache_paths", None),
            "window_len": getattr(ds, "window_len", None),
            "stride": getattr(ds, "stride", None),
        },
    }
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return log_path


def load_pretrained_ae(ae_ckpt_path: str, device: torch.device) -> MaskedIMUAutoEncoder:
    ckpt = torch.load(ae_ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    feat_dim = ckpt["feat_dim"]
    ae = MaskedIMUAutoEncoder(
        feat_dim=feat_dim,
        d_model=cfg.get("d_model", 384),
        nhead=cfg.get("nhead", 8),
        enc_layers=4,
        dec_layers=2,
        dropout=cfg.get("dropout", 0.1),
        max_t=cfg.get("max_t", 512),
    ).to(device)
    ae.load_state_dict(ckpt["model"], strict=True)
    print(f"[AE] loaded pretrained encoder from {ae_ckpt_path}")
    return ae


def get_cosine_lr(ep: int, base_lr: float, min_lr: float, total_epochs: int) -> float:
    t = min(max(ep / max(1, total_epochs), 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def log_epoch(log_path, stage, epoch, loss_avg, extra=None):
    rec = {"type": "epoch", "stage": int(stage), "epoch": int(epoch), "loss_avg": float(loss_avg)}
    if extra is not None:
        rec.update(extra)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def pack_y_from_xvis(x_vis_12: torch.Tensor) -> torch.Tensor:
    assert x_vis_12.shape[-1] == 12, f"expect Cin=12, got {x_vis_12.shape[-1]}"
    return torch.cat([x_vis_12[..., :3], x_vis_12[..., 6:]], dim=-1)


def gather_full_to_slots(x_full_10: torch.Tensor, vis_ids: torch.Tensor) -> torch.Tensor:
    B, T, _, C = x_full_10.shape
    K = vis_ids.shape[1]
    idx = vis_ids.unsqueeze(1).unsqueeze(-1).expand(B, T, K, C)
    return torch.gather(x_full_10, dim=2, index=idx)


def init_cano_model(mode: str, size: str, device: torch.device, pretrained_ae=None) -> nn.Module:
    if mode not in train_config.CANO_TRAIN_MODES:
        raise ValueError(f"unknown train mode: {mode!r}, expected one of {train_config.CANO_TRAIN_MODES}")

    common = dict(cin_state=9, cin_cond=9, cout=9, max_T=512, t_embed_dim=256)
    presets = {
        "S": dict(depth=4, nhead=4, ffn=384, enc_d_model=256, enc_layers=3, enc_nhead=4),
        "M": dict(depth=5, nhead=4, ffn=448, enc_d_model=320, enc_layers=4, enc_nhead=8),
        "B": dict(depth=6, nhead=4, ffn=512, enc_d_model=384, enc_layers=4, enc_nhead=8),
        "L": dict(depth=8, nhead=4, ffn=640, enc_d_model=448, enc_layers=5, enc_nhead=8),
        "XL": dict(depth=10, nhead=8, ffn=768, enc_d_model=512, enc_layers=6, enc_nhead=8),
    }
    if size not in presets:
        raise ValueError(f"unknown model size: {size!r}")
    preset = presets[size]

    if mode == "wo_encoder":
        cano_model = IMUCanonicalizationNoEncoder(
            pretrained_ae=None,
            depth=preset["depth"],
            nhead=preset["nhead"],
            ffn=preset["ffn"],
            enc_d_model=preset["enc_d_model"],
            dropout=0.1,
            **common,
        )
    elif mode == "wo_condition":
        cano_model = IMUCanonicalizationNoCondTokNoAdaLN(
            pretrained_ae=pretrained_ae,
            dropout=0.1,
            **common,
            **preset,
        )
    elif mode == "scratch":
        cano_model = IMUCanonicalization(
            pretrained_ae=None,
            dropout=0.1,
            **common,
            **preset,
        )
    elif mode == "finetune":
        cano_model = IMUCanonicalization(
            pretrained_ae=pretrained_ae,
            dropout=0.1,
            **common,
            **preset,
        )
    else:
        raise ValueError(f"unsupported train mode: {mode!r}")

    total_params = sum(p.numel() for p in cano_model.parameters())
    print(f"[Model] mode={mode} size={size} params={total_params / 1e6:.2f} M")
    return cano_model.to(device)


@dataclass
class TrainConfig:
    cache_paths: List[str]
    val_cache_paths: Optional[List[str]] = None
    window_len: int = 30
    stride: int = 10
    num_workers: int = 10
    val_samples: int = 8192
    val_interval: int = 5

    epochs: int = 500
    batch_size: int = 64
    grad_accum_steps: int = 1
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    use_amp: bool = True

    lr_head: float = 1e-3
    lr_enc: float = 1e-4
    warmup_epochs: int = 10
    min_lr_scale: float = 0.1
    factor: float = 0.5
    patience: int = 3
    threshold: float = 0.001
    cooldown: int = 2
    start_epoch: int = 10

    base_batch: int = 512
    enable_lr_scaling: bool = False
    lr_T: int = 200

    save_dir: str = "checkpoints/cano"
    log_name: str = "cano_single_stage"
    use_ddp: bool = False
    resume: bool = False
    resume_ckpt: Optional[str] = None
    resume_log: bool = True
    log_path: Optional[str] = None
    freeze_encoder: bool = False
    ae_ckpt_path: str = ""
    train_mode: str = "finetune"


def train_cano(cfg: TrainConfig, cano_model: nn.Module, ds=None):
    if cfg.train_mode in train_config.CANO_ENCODER_MODES:
        assert cfg.ae_ckpt_path, (
            f"cfg.ae_ckpt_path must be set for train_mode={cfg.train_mode!r}"
        )
    if cfg.use_ddp:
        rank, world_size, local_rank = ddp_init()
        device = torch.device("cuda", local_rank)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Single-GPU training requires CUDA, or set cfg.use_ddp=True for torchrun.")
        rank, world_size, local_rank = 0, 1, 0
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)

    cano_model.to(device)

    if cfg.freeze_encoder:
        if not hasattr(cano_model, "encoder"):
            raise ValueError("freeze_encoder=True but the selected model has no encoder branch")
        if is_main(rank):
            print("[Freeze] encoder parameters are frozen (requires_grad=False)")
        for p in cano_model.encoder.parameters():
            p.requires_grad_(False)

    if ds is None:
        ds = MaskedIMUCacheDatasetRandomMode(
            cache_paths=cfg.cache_paths,
            window_len=cfg.window_len,
            stride=cfg.stride,
            subsample_seed=2025,
        )

    if cfg.use_ddp:
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        dl = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn_random,
            persistent_workers=(cfg.num_workers > 0),
        )
    else:
        sampler = None
        dl = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn_random,
            persistent_workers=(cfg.num_workers > 0),
        )

    if is_main(rank) and cfg.val_cache_paths:
        val_ds = MaskedIMUCacheDatasetRandomMode(
            cache_paths=cfg.val_cache_paths,
            window_len=cfg.window_len,
            stride=cfg.stride,
            subsample_seed=9999,
        )
        if cfg.val_samples and cfg.val_samples > 0:
            n_val = min(len(val_ds), cfg.val_samples)
            val_indices = random.Random(12345).sample(range(len(val_ds)), k=n_val)
            val_ds = Subset(val_ds, val_indices)
        val_dl = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn_random,
            persistent_workers=(cfg.num_workers > 0),
        )
        print(f"[VAL] using separate val dataset. len={len(val_ds)}")
    else:
        val_dl = None

    def _get_group_lrs(opt):
        if len(opt.param_groups) == 1:
            return None, float(opt.param_groups[0]["lr"])
        return float(opt.param_groups[0]["lr"]), float(opt.param_groups[1]["lr"])

    def _set_group_lrs(opt, lr_head, lr_enc=None):
        if len(opt.param_groups) == 1:
            opt.param_groups[0]["lr"] = float(lr_head)
        else:
            opt.param_groups[0]["lr"] = float(lr_enc)
            opt.param_groups[1]["lr"] = float(lr_head)

    eff_batch = cfg.batch_size * world_size * cfg.grad_accum_steps
    scale = eff_batch / float(cfg.base_batch)
    lr_head = cfg.lr_head * scale if cfg.enable_lr_scaling else cfg.lr_head
    lr_enc = cfg.lr_enc * scale if cfg.enable_lr_scaling else cfg.lr_enc
    min_lr_head = lr_head * cfg.min_lr_scale
    min_lr_enc = lr_enc * cfg.min_lr_scale

    if is_main(rank):
        mode = "DDP" if cfg.use_ddp else "single-GPU"
        print(f"[{mode}] world={world_size} per_gpu={cfg.batch_size} accum={cfg.grad_accum_steps} => eff={eff_batch}")
        print(f"[LR] enc={lr_enc:.2e}, head={lr_head:.2e} (scale={scale:.3f}, base_batch={cfg.base_batch})")

    if cfg.use_ddp:
        cano_model = DDP(cano_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    base = unwrap_model(cano_model)
    head_params = [p for n, p in base.named_parameters() if (not n.startswith("encoder.")) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": head_params, "lr": lr_head}], weight_decay=cfg.weight_decay)

    if is_main(rank):
        n_trainable = sum(p.numel() for p in base.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in base.parameters())
        print(f"[Params] trainable={n_trainable}/{n_total} | groups={len(opt.param_groups)}")

    val_lr = ValPlateauLRScheduler(
        factor=cfg.factor,
        min_lr_enc=min_lr_enc,
        min_lr_head=min_lr_head,
        patience=cfg.patience,
        threshold=cfg.threshold,
        cooldown=cfg.cooldown,
        start_epoch=cfg.start_epoch,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    if is_main(rank):
        os.makedirs(cfg.save_dir, exist_ok=True)
        train_meta = asdict(cfg)
        train_meta.update(
            {
                "world_size": world_size,
                "dataset_len": len(ds),
                "effective_batch": eff_batch,
                "lr_head_scaled": lr_head,
                "lr_enc_scaled": lr_enc,
            }
        )
        if cfg.resume_log and cfg.log_path and os.path.isfile(cfg.log_path):
            log_path = cfg.log_path
            print(f"[log] resume existing log: {log_path}")
        else:
            log_path = create_run_log(
                cfg.save_dir, cfg.log_name, unwrap_model(cano_model), ds, train_meta, ae_path=cfg.ae_ckpt_path
            )
            print(f"[log] new log created: {log_path}")
        best_val = float("inf")
        best_epoch = -1
        best_path = os.path.join(cfg.save_dir, "cano_best.pth")
    else:
        log_path = None
        best_val = float("inf")
        best_epoch = -1
        best_path = None

    start_epoch = 1
    global_step = 0

    if cfg.resume and cfg.resume_ckpt and os.path.isfile(cfg.resume_ckpt):
        if is_main(rank):
            print(f"[resume] load {cfg.resume_ckpt}")
        map_loc = {"cuda:0": f"cuda:{local_rank}"} if cfg.use_ddp else device
        ckpt = torch.load(cfg.resume_ckpt, map_location=map_loc)
        unwrap_model(cano_model).load_state_dict(ckpt["model"], strict=True)
        if "opt" in ckpt:
            try:
                opt.load_state_dict(ckpt["opt"])
            except Exception as e:
                if is_main(rank):
                    print("[resume] opt load failed:", e)
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_val = ckpt.get("best_val", best_val)
        best_epoch = ckpt.get("best_epoch", best_epoch)
        if "val_lr" in ckpt:
            try:
                val_lr.load_state_dict(ckpt["val_lr"])
            except Exception as e:
                if is_main(rank):
                    print("[resume] val_lr load failed:", e)
        if is_main(rank):
            print(f"[resume] best_val={best_val:.6f} best_epoch={best_epoch}")

    @torch.no_grad()
    def run_validation():
        if val_dl is None:
            return None
        cano_model.eval()
        total, n = 0.0, 0
        for batch in val_dl:
            x_vis, x_full, vis_ids, _, _, _ = batch
            x_vis = x_vis.to(device, non_blocking=True)
            x_full = x_full.to(device, non_blocking=True)
            vis_ids = vis_ids.to(device, non_blocking=True)
            x_noisy_9 = pack_y_from_xvis(x_vis) if x_vis.shape[-1] == 12 else x_vis
            x_clean_9 = gather_full_to_slots(x_full, vis_ids)
            B = x_noisy_9.shape[0]
            t = torch.rand(B, device=device).view(B, 1, 1, 1)
            x_t = (1 - t) * x_noisy_9 + t * x_clean_9
            v_gt = x_clean_9 - x_noisy_9
            v_hat = cano_model(x_t_9=x_t, x_n_9=x_noisy_9, vis_ids=vis_ids, mem_pad_mask=None)
            if (not torch.isfinite(v_hat).all()) or (not torch.isfinite(v_gt).all()):
                continue
            total += float(torch.mean((v_hat - v_gt) ** 2).item())
            n += 1
        return total / max(1, n)

    for ep in range(start_epoch, cfg.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        cano_model.train()

        cur_lr_head = get_cosine_lr(ep, lr_head, min_lr_head, cfg.lr_T)
        cur_lr_enc = get_cosine_lr(ep, lr_enc, min_lr_enc, cfg.lr_T)
        if len(opt.param_groups) == 1:
            _set_group_lrs(opt, lr_head=cur_lr_head)
        else:
            _set_group_lrs(opt, lr_head=cur_lr_head, lr_enc=cur_lr_enc)

        if is_main(rank):
            lrE, lrH = _get_group_lrs(opt)
            desc = (
                f"[Train] Ep {ep}/{cfg.epochs} lrH={lrH:.2e}"
                if lrE is None
                else f"[Train] Ep {ep}/{cfg.epochs} lrE={lrE:.2e} lrH={lrH:.2e}"
            )
            pbar = tqdm(dl, desc=desc)
        else:
            pbar = dl

        running, steps = 0.0, 0
        opt.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar):
            x_vis, x_full, vis_ids, _, _, _ = batch
            x_vis = x_vis.to(device, non_blocking=True)
            x_full = x_full.to(device, non_blocking=True)
            vis_ids = vis_ids.to(device, non_blocking=True)

            if (not torch.isfinite(x_vis).all()) or (not torch.isfinite(x_full).all()):
                if is_main(rank):
                    print("[SKIP BATCH] non-finite input")
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue

            x_noisy_9 = x_vis
            x_clean_9 = gather_full_to_slots(x_full, vis_ids)
            B = x_noisy_9.shape[0]
            t = torch.rand(B, device=device).view(B, 1, 1, 1)
            x_t = (1 - t) * x_noisy_9 + t * x_clean_9
            v_gt = x_clean_9 - x_noisy_9

            with torch.amp.autocast("cuda", enabled=cfg.use_amp, dtype=torch.bfloat16):
                v_hat = cano_model(x_t_9=x_t, x_n_9=x_noisy_9, vis_ids=vis_ids, mem_pad_mask=None)
                if (not torch.isfinite(v_hat).all()) or (not torch.isfinite(v_gt).all()):
                    loss = None
                else:
                    loss = torch.mean((v_hat - v_gt) ** 2)
                    loss = torch.clamp(loss, max=5.0) / cfg.grad_accum_steps

            if loss is None or (not torch.isfinite(loss)):
                if is_main(rank):
                    print("[SKIP BATCH] non-finite v_hat/loss")
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.scale(loss).backward()

            if (step + 1) % cfg.grad_accum_steps == 0:
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(cano_model.parameters(), max_norm=1e9)
                if not torch.isfinite(grad_norm):
                    if is_main(rank):
                        print(f"[SKIP STEP] grad_norm is NaN/Inf -> norm={grad_norm}")
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            running += float(loss.item()) * cfg.grad_accum_steps
            steps += 1
            global_step += 1
            if is_main(rank):
                avg_loss = running / max(1, steps)
                pbar.set_postfix({"loss": f"{loss.item():.7f}", "avg": f"{avg_loss:.7f}"})

        train_avg = torch.tensor(running / max(1, steps), device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(train_avg, op=dist.ReduceOp.AVG)

        val_loss = None
        if is_main(rank) and (ep % cfg.val_interval == 0):
            val_loss = run_validation()
            print(f"[Ep {ep}] train={train_avg.item():.6f} | val={val_loss:.6f}")

        val_tensor = torch.tensor([-1.0], device=device)
        if is_main(rank) and val_loss is not None:
            val_tensor[0] = float(val_loss)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(val_tensor, src=0)
        val_loss_all = None if val_tensor.item() < 0 else float(val_tensor.item())

        if is_main(rank) and val_loss_all is not None and val_loss_all < best_val:
            best_val = val_loss_all
            best_epoch = ep
            torch.save(
                {
                    "model": unwrap_model(cano_model).state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": ep,
                    "global_step": global_step,
                    "cfg": asdict(cfg),
                    "best_val": float(best_val),
                    "best_epoch": int(best_epoch),
                    "val_lr": val_lr.state_dict(),
                },
                best_path,
            )
            print(f"[BEST] Ep {ep} val={best_val:.6f} -> {best_path}")

        do_reduce = False
        new_lr_enc = None
        new_lr_head = None
        if is_main(rank):
            lrE, lrH = _get_group_lrs(opt)
            if lrE is None:
                do_reduce, _, new_lr_head = val_lr.step(ep, val_loss_all, 0.0, lrH)
            else:
                do_reduce, new_lr_enc, new_lr_head = val_lr.step(ep, val_loss_all, lrE, lrH)

        flag = torch.tensor([1 if do_reduce else 0], device=device, dtype=torch.int32)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(flag, src=0)
        do_reduce = bool(flag.item())

        if do_reduce:
            if len(opt.param_groups) == 1:
                lr_tensor = torch.zeros(1, device=device, dtype=torch.float32)
                if is_main(rank):
                    lr_tensor[0] = float(new_lr_head)
                if dist.is_available() and dist.is_initialized():
                    dist.broadcast(lr_tensor, src=0)
                _set_group_lrs(opt, lr_head=float(lr_tensor[0].item()))
                if is_main(rank):
                    print(f"[LR REDUCE][val plateau] ep={ep} -> lr_head={float(lr_tensor[0].item()):.2e}")
            else:
                lr_tensor = torch.zeros(2, device=device, dtype=torch.float32)
                if is_main(rank):
                    lr_tensor[0] = float(new_lr_enc)
                    lr_tensor[1] = float(new_lr_head)
                if dist.is_available() and dist.is_initialized():
                    dist.broadcast(lr_tensor, src=0)
                _set_group_lrs(opt, lr_head=float(lr_tensor[1].item()), lr_enc=float(lr_tensor[0].item()))
                if is_main(rank):
                    print(
                        f"[LR REDUCE][val plateau] ep={ep} -> "
                        f"lr_enc={float(lr_tensor[0].item()):.2e}, lr_head={float(lr_tensor[1].item()):.2e}"
                    )

        if is_main(rank):
            print(f"[Ep {ep}] train={train_avg.item():.6f} | best_val={best_val:.6f} (ep{best_epoch})")
            lrE, lrH = _get_group_lrs(opt)
            extra = {
                "global_step": int(global_step),
                "lr_head": float(lrH),
                "eff_batch": int(eff_batch),
                "lr_enc": float(lrE) if lrE is not None else 0.0,
            }
            if val_loss is not None:
                extra["val_loss"] = float(val_loss)
            log_epoch(log_path, stage=0, epoch=ep, loss_avg=train_avg.item(), extra=extra)

            if (ep % 20 == 0) or (ep == cfg.epochs):
                save_path = os.path.join(cfg.save_dir, f"cano_ep{ep}.pth")
                torch.save(
                    {
                        "model": unwrap_model(cano_model).state_dict(),
                        "opt": opt.state_dict(),
                        "epoch": ep,
                        "global_step": global_step,
                        "cfg": asdict(cfg),
                        "best_val": float(best_val),
                        "best_epoch": int(best_epoch),
                        "val_lr": val_lr.state_dict(),
                    },
                    save_path,
                )
                print(f"[Save] {save_path}")

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def build_train_config() -> TrainConfig:
    return TrainConfig(
        train_mode=train_config.CANO_TRAIN_MODE,
        cache_paths=list(train_config.CANO_TRAIN_CACHE_PATHS),
        val_cache_paths=list(train_config.CANO_VAL_CACHE_PATHS) if train_config.CANO_VAL_CACHE_PATHS else None,
        window_len=train_config.CANO_WINDOW_LEN,
        stride=train_config.CANO_STRIDE,
        epochs=train_config.CANO_EPOCHS,
        batch_size=train_config.CANO_BATCH_SIZE,
        grad_accum_steps=train_config.CANO_GRAD_ACCUM_STEPS,
        lr_head=train_config.CANO_LR_HEAD,
        lr_enc=train_config.CANO_LR_ENC,
        warmup_epochs=train_config.CANO_WARMUP_EPOCHS,
        min_lr_scale=train_config.CANO_MIN_LR_SCALE,
        lr_T=train_config.CANO_LR_T,
        val_interval=train_config.CANO_VAL_INTERVAL,
        val_samples=train_config.CANO_VAL_SAMPLES,
        num_workers=train_config.CANO_NUM_WORKERS,
        save_dir=train_config.CANO_SAVE_DIR,
        log_name=train_config.CANO_LOG_NAME,
        use_ddp=train_config.CANO_USE_DDP,
        resume=train_config.CANO_RESUME,
        resume_ckpt=train_config.CANO_RESUME_CKPT,
        resume_log=train_config.CANO_RESUME_LOG,
        log_path=train_config.CANO_LOG_PATH,
        freeze_encoder=train_config.CANO_FREEZE_ENCODER,
        ae_ckpt_path=train_config.CANO_AE_CKPT_PATH,
    )


if __name__ == "__main__":
    set_seed(123)
    cfg = build_train_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained_ae = None
    if cfg.train_mode in train_config.CANO_ENCODER_MODES:
        pretrained_ae = load_pretrained_ae(cfg.ae_ckpt_path, device)

    cano_model = init_cano_model(
        cfg.train_mode,
        train_config.CANO_MODEL_SIZE,
        device,
        pretrained_ae=pretrained_ae,
    )
    train_cano(cfg, cano_model)
