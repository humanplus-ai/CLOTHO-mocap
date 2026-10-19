"""
Minimal inference + evaluation entry for external submission (no bundled datasets;
paths and weights are configured in `paths.py`).

Run from this directory:
  python run_eval.py
"""
import os
import math
import time
import torch
import articulate as art
from typing import List
from types import SimpleNamespace

import paths
from neural_backbone import IMUCanonicalization, IMUCanonicalizationNoEncoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rotation_angle_deg(R_pred: torch.Tensor, R_gt: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    R_pred = R_pred.to(torch.float64)
    R_gt = R_gt.to(torch.float64)
    R_rel = R_pred @ R_gt.transpose(-1, -2)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos = (trace - 1.0) / 2.0
    cos = torch.clamp(cos, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos) * (180.0 / math.pi)


def project_to_so3(R: torch.Tensor) -> torch.Tensor:
    R = R.to(torch.float64)
    U, _, Vh = torch.linalg.svd(R)
    R_proj = U @ Vh
    det = torch.det(R_proj)
    mask = det < 0
    if mask.any():
        U_fix = U.clone()
        U_fix[mask, :, -1] *= -1
        R_proj = U_fix @ Vh
    return R_proj.to(torch.float32)


def run_imu_canonicalize_on_sequence2(
    cano_model,
    imu_noisy_9,
    imu_ids: List[int],
    chunk_len: int,
    K_out: int = 10,
    hop: int = None,
):
    """
    Sliding-window inference with overlap-add. Single forward per chunk: clean = x + v.
    Returns [T, K_out, 9].
    """
    cano_model.eval()
    T, K_in, C = imu_noisy_9.shape
    assert C == 9
    assert len(imu_ids) == K_in

    if hop is None:
        hop = chunk_len // 2 or 1
    if chunk_len < 1 or hop < 1 or hop > chunk_len:
        raise ValueError("Require 1 <= hop <= chunk_len")

    vis_ids_full = torch.arange(K_out, dtype=torch.long, device=device).unsqueeze(0)
    out_accum = torch.zeros(T, K_out, 9, dtype=torch.float32, device=device)
    w_accum = torch.zeros(T, 1, 1, dtype=torch.float32, device=device)

    with torch.no_grad():
        start = 0
        while start < T:
            end = min(start + chunk_len, T)
            chunk = imu_noisy_9[start:end].to(device)
            L = end - start

            x_vis = torch.zeros(1, L, K_out, 9, dtype=torch.float32, device=device)
            x_vis[0, :, imu_ids, :] = chunk

            v = cano_model(
                x_t_9=x_vis,
                x_n_9=x_vis,
                vis_ids=vis_ids_full,
                mem_pad_mask=None,
            )
            clean_9 = (x_vis + v).squeeze(0)

            idx = torch.arange(L, device=device, dtype=torch.float32)
            if L > 1:
                center = (L - 1) / 2.0
                w = 1.0 - (torch.abs(idx - center) / center).clamp_(0, 1)
            else:
                w = torch.ones(1, device=device)
            # Boundary frames must contribute even without overlapping windows.
            w = w.clamp_min(0.1).view(L, 1, 1)

            out_accum[start:end] += w * clean_9
            w_accum[start:end] += w
            start += hop

    if not (w_accum > 0).all():
        raise RuntimeError("Canonicalization left uncovered frames")
    return out_accum / w_accum


def nanmean(x):
    m = ~torch.isnan(x)
    return x[m].mean().item() if m.sum() > 0 else float("nan")


def eval_and_save_full(cano_model, config, evaluate=True, combo=None):
    imu_out_num = 10
    acc_sse_den = torch.zeros(imu_out_num, dtype=torch.float64)
    acc_cnt_den = torch.zeros(imu_out_num, dtype=torch.int64)
    acc_sse_noisy = torch.zeros(imu_out_num, dtype=torch.float64)
    acc_cnt_noisy = torch.zeros(imu_out_num, dtype=torch.int64)
    rot_sum_den = torch.zeros(imu_out_num, dtype=torch.float64)
    rot_cnt_den = torch.zeros(imu_out_num, dtype=torch.int64)
    rot_sum_noisy = torch.zeros(imu_out_num, dtype=torch.float64)
    rot_cnt_noisy = torch.zeros(imu_out_num, dtype=torch.int64)

    leaf_paths = []
    for r, d, _ in os.walk(config.root_path):
        if not d:
            leaf_paths.append(r)
    leaf_paths.sort()

    for dir_path in leaf_paths:
        acc_n = torch.load(os.path.join(dir_path, "acc.pt")).squeeze(-1)
        rot_n = torch.load(os.path.join(dir_path, "rot.pt"))
        if acc_n.shape[1] == 11:
            acc_n = torch.cat([acc_n[:, :5], acc_n[:, 6:]], dim=1)
            rot_n = torch.cat([rot_n[:, :5], rot_n[:, 6:]], dim=1)
        if combo is not None:
            acc_n = acc_n[:, combo, :]
            rot_n = rot_n[:, combo, :]

        T = acc_n.shape[0]
        acc_n_scaled = acc_n / 30.0
        imu_noisy_9 = torch.cat(
            [
                acc_n_scaled,
                art.math.rotation_matrix_to_r6d(rot_n.reshape(-1, 3, 3)).reshape(T, -1, 6),
            ],
            dim=-1,
        )

        den_9 = run_imu_canonicalize_on_sequence2(
            cano_model,
            imu_noisy_9,
            config.IMU_IDS,
            config.chunk_len,
            hop=config.hop,
        ).cpu()
        den_acc = den_9[..., :3] * 30.0
        den_rot = art.math.r6d_to_rotation_matrix(den_9[..., 3:9].reshape(-1, 6)).reshape(T, 10, 3, 3)

        if evaluate:
            gt_acc = torch.load(os.path.join(dir_path, "vacc_10.pt"))
            gt_rot = torch.load(os.path.join(dir_path, "vrot_10.pt"))

            for pos_in_input, imu_idx in enumerate(config.IMU_IDS):
                diff_acc = den_acc[:, imu_idx] - gt_acc[:, imu_idx]
                acc_sse_den[imu_idx] += (diff_acc ** 2).sum().item()
                acc_cnt_den[imu_idx] += diff_acc.numel()
                rot_sum_den[imu_idx] += rotation_angle_deg(
                    project_to_so3(den_rot[:, imu_idx]),
                    project_to_so3(gt_rot[:, imu_idx]),
                ).sum().item()
                rot_cnt_den[imu_idx] += T

                diff_noisy = acc_n[:, pos_in_input] - gt_acc[:, imu_idx]
                acc_sse_noisy[imu_idx] += (diff_noisy ** 2).sum().item()
                acc_cnt_noisy[imu_idx] += diff_noisy.numel()
                rot_sum_noisy[imu_idx] += rotation_angle_deg(
                    project_to_so3(rot_n[:, pos_in_input]),
                    project_to_so3(gt_rot[:, imu_idx]),
                ).sum().item()
                rot_cnt_noisy[imu_idx] += T

    if evaluate:
        per_acc_den = acc_sse_den / acc_cnt_den.clamp(min=1)
        per_acc_noisy = acc_sse_noisy / acc_cnt_noisy.clamp(min=1)
        per_rot_den = rot_sum_den / rot_cnt_den.clamp(min=1)
        per_rot_noisy = rot_sum_noisy / rot_cnt_noisy.clamp(min=1)

        print("\n" + "=" * 20 + " Per-IMU Results " + "=" * 20)
        for i in config.IMU_IDS:
            print(
                f"[IMU {i:02d}, {config.parts[i]}] "
                f"Denoised Acc MSE: {per_acc_den[i]:.6f} | Noisy Acc MSE: {per_acc_noisy[i]:.6f} || "
                f"Denoised Rot Deg: {per_rot_den[i]:.6f} | Noisy Rot Deg: {per_rot_noisy[i]:.6f}"
            )

        return {
            "acc": nanmean(per_acc_den[config.IMU_IDS]),
            "acc_n": nanmean(per_acc_noisy[config.IMU_IDS]),
            "rot": nanmean(per_rot_den[config.IMU_IDS]),
            "rot_n": nanmean(per_rot_noisy[config.IMU_IDS]),
        }
    return None


def append_results_to_log(log_file, model_path, test_path, results):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 50 + "\n")
        f.write(f"Test Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model Path: {model_path}\n")
        f.write(f"Data Path:  {test_path}\n")
        f.write("Summary Results (Selected IMUs):\n")
        f.write(f"  - Acc MSE: {results['acc']:.6f} (Noisy: {results['acc_n']:.6f})\n")
        f.write(f"  - Rot Deg: {results['rot']:.6f} (Noisy: {results['rot_n']:.6f})\n")
        f.write("=" * 50 + "\n")


def make_eval_config(name, root_path, imu_ids, combo=None, log_file=None):
    return SimpleNamespace(
        name=name,
        chunk_len=paths.DEFAULT_CHUNK_LEN,
        hop=paths.DEFAULT_HOP,
        parts=paths.SLOT_LABELS,
        root_path=root_path,
        IMU_IDS=imu_ids,
        combo=combo,
        log_file=log_file if log_file is not None else f"logs/{name}_log.txt",
    )


def build_eval_configs():
    return {key: make_eval_config(name=key, **spec) for key, spec in paths.EVAL_SUITE.items()}


def init_model(size):
    common = dict(cin_state=9, cin_cond=9, cout=9, max_T=512, t_embed_dim=256)
    if size == "S":
        cano_model = IMUCanonicalization(
            pretrained_ae=None, depth=4, nhead=4, ffn=384, dropout=0.1,
            enc_d_model=256, enc_layers=3, enc_nhead=4, **common,
        ).to(device)
    elif size == "M":
        cano_model = IMUCanonicalization(
            pretrained_ae=None, depth=5, nhead=4, ffn=448, dropout=0.1,
            enc_d_model=320, enc_layers=4, enc_nhead=8, **common,
        ).to(device)
    elif size == "B":
        cano_model = IMUCanonicalization(
            pretrained_ae=None, depth=6, nhead=4, ffn=512, dropout=0.1,
            enc_d_model=384, enc_layers=4, enc_nhead=8, **common,
        ).to(device)
    elif size == "L":
        cano_model = IMUCanonicalization(
            pretrained_ae=None, depth=8, nhead=4, ffn=640, dropout=0.1,
            enc_d_model=448, enc_layers=5, enc_nhead=8, **common,
        ).to(device)
    elif size == "XL":
        cano_model = IMUCanonicalization(
            pretrained_ae=None, depth=10, nhead=8, ffn=768, dropout=0.1,
            enc_d_model=512, enc_layers=6, enc_nhead=8, **common,
        ).to(device)
    elif size == "wo_condition":
        cano_model = IMUCanonicalizationNoEncoder(
            pretrained_ae=None, depth=6, nhead=4, ffn=512, dropout=0.1, **common,
        ).to(device)
    else:
        raise ValueError(f"unknown model size: {size}")

    total_params = sum(p.numel() for p in cano_model.parameters())
    print(f"Total params: {total_params / 1e6:.2f} M")
    return cano_model


def main():
    cano_model = init_model(size=paths.MODEL_SIZE)
    ckpt = torch.load(paths.WEIGHT_PATH, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cano_model.load_state_dict(state, strict=True)

    eval_configs = build_eval_configs()
    for set_name in paths.RUN_SETS:
        if set_name not in eval_configs:
            raise KeyError(f"RUN_SETS contains unknown key {set_name!r}")
        test_config = eval_configs[set_name]
        metrics = eval_and_save_full(
            cano_model,
            test_config,
            evaluate=True,
            combo=test_config.combo,
        )

        print("\n===== Mean Over Selected IMUs =====")
        print(f"Denoised Acc MSE: {metrics['acc']:.6f} | Noisy Acc MSE: {metrics['acc_n']:.6f}")
        print(f"Denoised Rot Deg: {metrics['rot']:.6f} | Noisy Rot Deg: {metrics['rot_n']:.6f}")

        log_dir = os.path.dirname(test_config.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        append_results_to_log(
            test_config.log_file, paths.WEIGHT_PATH, test_config.root_path, metrics
        )
        print(f"\nLog appended to: {test_config.log_file}")


if __name__ == "__main__":
    from torch.multiprocessing import freeze_support

    freeze_support()
    main()
