import os
import torch
import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import articulate as art
from data import ClothData
from config import Paths

from typing import Optional, List, Tuple



def make_masked_cache3(
    acc_noisy: torch.Tensor,         # [L,10,3]
    rot_noisy: torch.Tensor,         # [L,10,3,3]
    save_dir: str,
    dataset: Optional[str] = None,
    w_noisy: Optional[torch.Tensor] = None,
    acc_clean: Optional[torch.Tensor] = None,
    rot_clean: Optional[torch.Tensor] = None,
    use_clean_as_full: bool = False,
    acc_scale: float = 30.0,
    fps = 30,
):
    os.makedirs(save_dir, exist_ok=True)

    def pack_x(acc: torch.Tensor, w: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        acc = acc.float() / float(acc_scale)
        # 将旋转矩阵转为 r6d [L, 10, 6]
        rot_r6d = art.math.rotation_matrix_to_r6d(rot.reshape(-1, 3, 3)).reshape(acc.shape[0], 10, 6)
        # 拼接为 [L, 10, 12] (3 acc + 3 w + 6 r6d)
        # return torch.cat([acc, w, rot_r6d], dim=-1)
        return torch.cat([acc,  rot_r6d], dim=-1)

    # 1. 计算 noisy 输入的特征包
    rot_noisy = rot_noisy.float().reshape(acc_noisy.shape[0], 10, 3, 3)
    # if w_noisy is None:
    #     # 计算角速度 w
    #     w_noisy = art.math.rotation_matrix_to_axis_angle(
    #         rot_noisy[:-1].transpose(2, 3).matmul(rot_noisy[1:])
    #     ).view(-1, 10, 3) * fps
    #     w_noisy = torch.cat((w_noisy, torch.zeros_like(w_noisy[:1])))
    
    x_in = pack_x(acc_noisy, w_noisy, rot_noisy)  # [L, 10, 12]
    L, N, C = x_in.shape

    # 2. 准备 target (x_full)
    if use_clean_as_full:
        # 如果有 clean 数据，则 pack clean 作为 ground truth
        # 注意：这里也需要计算 clean 的 w
        rot_clean = rot_clean.float().reshape(L, 10, 3, 3)
        w_clean = art.math.rotation_matrix_to_axis_angle(
            rot_clean[:-1].transpose(2, 3).matmul(rot_clean[1:])
        ).view(-1, 10, 3) * 30
        w_clean = torch.cat((w_clean, torch.zeros_like(w_clean[:1])))
        x_full = pack_x(acc_clean, w_clean, rot_clean)
    else:
        x_full = x_in

    # 在 make_masked_cache2 里，把 x_in 计算好之后：

    patterns = [
        # dict(mode=0, mask_idx=[2, 3, 7, 8]), #6IMU full body
        # dict(mode=1, mask_idx=[2, 3, 5, 6, 7, 8]), #4IMU upper
        # dict(mode=2, mask_idx=[]),  # 全可见 #10IMU full
        # dict(mode=3, mask_idx=[0, 1, 5, 6, 7, 8]), #4 IMU shirt
        # dict(mode=4, mask_idx=[5, 6, 7, 8]),  #6IMU upper
        # dict(mode=5, mask_idx=[2, 3]),
        dict(mode= 1, vis_idx=[0, 1, 5, 6, 4, 9], mask_idx=[2, 3, 7, 8]), # [左手腕，右手腕，左小腿，右小腿，back, root]  6
        dict(mode= 2, vis_idx= [0, 1, 4, 9], mask_idx=[2,3,5,6,7,8]), #[左手腕，右手腕，back,  root]  4
        dict(mode= 3, vis_idx= [2, 3, 4, 9], mask_idx=[0,1,5,6,7,8]), #[左上臂，右上臂，back， root]  4
        dict(mode =0,vis_idx=list(range(10)), mask_idx=[]), #[左手腕，右手腕，左上臂，右上臂，back， 左小腿，右小腿，左大腿，右大腿， root]  10
        dict(mode =4,vis_idx=[0,1,9], mask_idx=[2,3,4,5,6,7,8]), #[左手腕，右手腕，root]
        dict(mode =5,vis_idx=[0,1,2,3,4,5,6,9], mask_idx=[2,3,4,5,6,7,8]),#[左手腕，右手腕，左上臂，右上臂，back， 左小腿，右小腿，左大腿，右大腿，root] 8
        # ✅ 新增：随机 mask 模式（不在这里做置零）
        dict(mode=6, mask_idx=None, random_mask=True,
            mask_pool=list(range(10)),   # 你也可以只让它从 [2,3,5,6,7,8] 里挑
            min_mask=0, max_mask=7),

            
    ]

    for pat in patterns:
        # 固定模式：按你原逻辑置零
        if pat.get("random_mask", False):
            x_vis = x_in  # base，不置零
            masked_sensor_mask = torch.zeros(10, dtype=torch.float32)  # 占位，训练时会重算
        else:
            mask_idx = pat["mask_idx"]
            x_vis = x_in.clone()
            if len(mask_idx) > 0:
                x_vis[:, mask_idx, :] = 0.0
            masked_sensor_mask = torch.zeros(10, dtype=torch.float32)
            if len(mask_idx) > 0:
                masked_sensor_mask[mask_idx] = 1.0

        vis_ids = torch.arange(10, dtype=torch.long)
        pad_mask = torch.zeros(10, dtype=torch.bool)

        out = {
            "x_full": x_full,     # [L,10,12]
            "x_vis": x_vis,       # 固定模式：已mask；随机模式：base
            "x_in": x_in,         # ✅ 建议总是存，方便随机模式直接用
            "vis_ids": vis_ids,
            "pad_mask": pad_mask,
            "masked_sensor_mask": masked_sensor_mask,
            "mode": pat["mode"],
            "dataset": dataset,
            "acc_scale": float(acc_scale),

            # ✅ 随机 mask 的 meta
            "random_mask": bool(pat.get("random_mask", False)),
            "mask_pool": pat.get("mask_pool", None),
            "min_mask": pat.get("min_mask", None),
            "max_mask": pat.get("max_mask", None),
        }

        name = dataset or "data"
        suffix = "_cleanfull" if use_clean_as_full else ""
        save_path = os.path.join(save_dir, f"{name}_masked_mode{pat['mode']}{suffix}.pt")
        torch.save(out, save_path)

def get_seq_subset_from_tensor(acc, rot, seq_len_list, ratio=0.25):
    """
    根据序列长度列表，从拼接好的大 Tensor 中随机抽取 1/4 的完整序列
    """
    num_seqs = len(seq_len_list)
    num_to_keep = max(1, int(num_seqs * ratio))
    
    # 1. 随机选择序列索引
    keep_indices = torch.randperm(num_seqs)[:num_to_keep].tolist()
    
    # 2. 计算每个序列在全量 Tensor 中的起始位置 (Start Offsets)
    # 例如 seq_lens = [10, 20, 15] -> offsets = [0, 10, 30]
    offsets = [0] + torch.cumsum(torch.tensor(seq_len_list), dim=0).tolist()[:-1]
    
    selected_acc = []
    selected_rot = []
    
    for idx in keep_indices:
        start = offsets[idx]
        end = start + seq_len_list[idx]
        selected_acc.append(acc[start:end])
        selected_rot.append(rot[start:end])
        
    # 重新拼回大张量
    return torch.cat(selected_acc, dim=0), torch.cat(selected_rot, dim=0)

# --- Taichi 执行部分 ---
# 注意：确保你的 load_data 返回了 seq_len_list
taichi_noisy = ClothData.load_data(
    Paths.taichi_imu10_train_data_path,
    data_type='all',
    load_sim_imu_data=False,      # noisy: acc.pt / rot.pt
    only_imu = True,
    rot_type='rotation_matrix',
    pose_type='r6d',
    imu_num=10,
    alin2root=False,
    load_w = False,
)
taichi_acc = taichi_noisy["acc_loose"]
taichi_rot = taichi_noisy["rot_loose"]
taichi_seq_lens = taichi_noisy["seq_len_list"] # 获取长度列表

t_acc_sub, t_rot_sub = get_seq_subset_from_tensor(taichi_acc, taichi_rot, taichi_seq_lens,ratio = 1)

make_masked_cache3(acc_noisy=t_acc_sub, rot_noisy=t_rot_sub, 
                  save_dir='data/10IMU_100h_wo_w', dataset='real', fps=30)


# taichi_noisy = ClothData.load_data(
#     Paths.taichi_imu10_train_data_path,
#     data_type='all',
#     load_sim_imu_data=False,      # noisy: acc.pt / rot.pt
#     only_imu = True,
#     rot_type='rotation_matrix',
#     pose_type='r6d',
#     imu_num=10,
#     alin2root=False,
#     load_w = False,
# )

# make_masked_cache3(taichi_noisy["acc_loose"],taichi_noisy["rot_loose"],'data/10IMU_100h_wo_w','real',w_noisy = None,fps=30)
# make_masked_cache3(taichi_noisy["acc_loose"],taichi_noisy["rot_loose"],'data/10IMU_100h_wo_w','real',w_noisy = taichi_noisy["w_loose"],fps=30)


# amass_acc = torch.load(os.path.join(Paths.amass_processed_data_path,'vacc.pt'),weights_only=True)
# # amass_acc = torch.cat(amass_acc,dim=0)
# amass_rot = torch.load(os.path.join(Paths.amass_processed_data_path,'vrot.pt'),weights_only=True)
# # amass_rot = torch.cat(amass_rot,dim=0)
# amass_acc_30_list = []
# amass_rot_30_list = []
# for acc, rot in tqdm(list(zip(amass_acc, amass_rot)), total=len(amass_rot)):
#     acc30 = acc[::2].contiguous()
#     rot30 = rot[::2].contiguous()
#     amass_acc_30_list.append(acc30)
#     amass_rot_30_list.append(rot30)
# amass_acc = torch.cat(amass_acc_30_list,dim=0)
# amass_rot = torch.cat(amass_rot_30_list,dim=0)

# # amass_w = torch.load(os.path.join(Paths.amass_processed_data_path,'vw.pt'),weights_only=True)
# # amass_w = torch.cat(amass_w,dim=0)

# make_masked_cache3(acc_noisy= amass_acc,rot_noisy = amass_rot,w_noisy=None,save_dir='data/amass_wo_w',dataset='amass_wo_w',use_clean_as_full=False,fps=30)




def get_seq_subset_from_list(acc_list, rot_list, ratio=0.25):
    """
    直接从 list (seqs) 中抽取 1/4 的序列
    """
    num_seqs = len(acc_list)
    num_to_keep = max(1, int(num_seqs * ratio))
    
    # 随机索引
    indices = torch.randperm(num_seqs)[:num_to_keep]
    
    sub_acc_list = [acc_list[i] for i in indices]
    sub_rot_list = [rot_list[i] for i in indices]
    
    return sub_acc_list, sub_rot_list

# --- AMASS 执行部分 ---
amass_acc = torch.load(os.path.join(Paths.amass_processed_data_path, 'vacc.pt'), weights_only=True)
amass_rot = torch.load(os.path.join(Paths.amass_processed_data_path, 'vrot.pt'), weights_only=True)

# 1. 抽取 1/4 的完整视频序列
a_acc_list_sub, a_rot_list_sub = get_seq_subset_from_list(amass_acc, amass_rot,ratio =  1)

# 2. 对抽出的序列进行 30fps 下采样并拼接
amass_acc_30 = []
amass_rot_30 = []
for acc, rot in tqdm(zip(a_acc_list_sub, a_rot_list_sub), total=len(a_acc_list_sub)):
    amass_acc_30.append(acc[::2].contiguous())
    amass_rot_30.append(rot[::2].contiguous())

amass_acc_final = torch.cat(amass_acc_30, dim=0)
amass_rot_final = torch.cat(amass_rot_30, dim=0)

make_masked_cache3(acc_noisy=amass_acc_final, rot_noisy=amass_rot_final,
                  save_dir='data/amass_wo_w', dataset='amass_wo_w', fps=30)