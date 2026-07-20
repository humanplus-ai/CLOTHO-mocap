"""Lazy-loading cache dataset for IMU canonicalization training (submission build)."""
import gc
import random
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset


class MaskedIMUCacheDatasetRandomMode(Dataset):
    """
    Supports two cache formats:
    A) Legacy static-mask caches with x_vis / x_full / masked_sensor_mask
    B) random_mode single-file caches with x_in / x_full / patterns

    Returns per sample:
      x_vis [T,10,C], x_full [T,10,C*], vis_ids [10], pad_mask [10], msm [10], global_idx int
    """

    def __init__(
        self,
        cache_paths: List[str],
        window_len: int = 60,
        stride: int = 30,
        subsample_seed: int = 123,
        cache_keep_ratio: float = 1.0,
        cache_keep_seed: int = 123,
        lru_cache_size: int = 2,
        use_mmap: bool = True,
    ):
        super().__init__()
        assert len(cache_paths) > 0

        self.cache_paths = list(cache_paths)
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.subsample_seed = int(subsample_seed)
        self.cache_keep_ratio = float(cache_keep_ratio)
        self.cache_keep_seed = int(cache_keep_seed)
        self.lru_cache_size = int(lru_cache_size)
        self.use_mmap = bool(use_mmap)

        self._lru: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        self._epoch = 0

        full_index: List[Tuple[int, int]] = []
        for cid, p in enumerate(self.cache_paths):
            cache = self._load_cache_once(p)
            if isinstance(cache, dict) and ("clips" in cache):
                for k in range(len(cache["clips"])):
                    full_index.append((cid, k))
            else:
                x_any = cache.get("x_in", cache.get("x_vis"))
                if not torch.is_tensor(x_any):
                    raise ValueError(f"cache missing x_in/x_vis tensor: {p}")
                length = int(x_any.shape[0])
                if length >= self.window_len:
                    for s in range(0, length - self.window_len + 1, self.stride):
                        full_index.append((cid, s))
            del cache
            gc.collect()

        if not full_index:
            raise ValueError("No training samples found. Check cache content/window_len/stride.")

        if self.cache_keep_ratio < 1.0:
            by_cid: Dict[int, List[Tuple[int, int]]] = {}
            for item in full_index:
                by_cid.setdefault(item[0], []).append(item)
            rng = random.Random(self.cache_keep_seed)
            full_index = []
            for items in by_cid.values():
                items = items[:]
                rng.shuffle(items)
                keep_n = max(1, int(len(items) * self.cache_keep_ratio))
                full_index.extend(items[:keep_n])

        self.index = full_index
        x_vis, x_full, _, _, _, _ = self._get_item_by_index(0)
        self.K = x_vis.shape[1]
        self.C = x_vis.shape[2]
        assert x_full.shape[1] == 10

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return len(self.index)

    def _load_cache_once(self, path: str) -> Dict[str, Any]:
        if self.use_mmap:
            return torch.load(str(path), map_location="cpu", mmap=True)
        return torch.load(str(path), map_location="cpu")

    def _get_cache(self, cid: int) -> Dict[str, Any]:
        if cid in self._lru:
            cache = self._lru.pop(cid)
            self._lru[cid] = cache
            return cache
        cache = self._load_cache_once(self.cache_paths[cid])
        self._lru[cid] = cache
        while len(self._lru) > self.lru_cache_size:
            self._lru.popitem(last=False)
        return cache

    def _apply_random_mode(self, x_base: torch.Tensor, cache: dict, global_idx: int):
        patterns = cache.get("patterns")
        if patterns is None or len(patterns) == 0:
            raise ValueError("random_mode=True but cache['patterns'] missing/empty")
        seed = (self.subsample_seed * 1000003) + self._epoch * 10007 + int(global_idx)
        pat = random.Random(seed).choice(patterns)
        vis_idx = pat["vis_idx"]
        mask_idx = pat["mask_idx"]
        x_vis = torch.zeros_like(x_base)
        x_vis[:, vis_idx, :] = x_base[:, vis_idx, :]
        msm = torch.zeros(10, dtype=torch.float32)
        if len(mask_idx) > 0:
            msm[mask_idx] = 1.0
        return x_vis, msm

    def _apply_random_mask(self, x_base: torch.Tensor, cache: dict, global_idx: int):
        pool = cache.get("mask_pool", list(range(10)))
        min_mask = int(cache.get("min_mask", 2))
        max_mask = min(int(cache.get("max_mask", 6)), len(pool) - 1)
        seed = (self.subsample_seed * 1000003) + self._epoch * 10007 + int(global_idx)
        rng = random.Random(seed)
        mask_idx = rng.sample(pool, k=rng.randint(min_mask, max_mask))
        x_vis = x_base.clone()
        x_vis[:, mask_idx, :] = 0.0
        msm = torch.zeros(10, dtype=torch.float32)
        msm[mask_idx] = 1.0
        return x_vis, msm

    def __getitem__(self, idx):
        return self._get_item_by_index(idx)

    def _get_item_by_index(self, global_idx: int):
        cid, s_or_k = self.index[global_idx]
        cache = self._get_cache(cid)

        if "clips" in cache:
            clip = cache["clips"][s_or_k]
            if not isinstance(clip, dict):
                raise ValueError("cache['clips'][k] must be a dict")
            x_base = clip.get("x_in", clip.get("x_vis"))
            if x_base is None:
                raise ValueError("clip missing x_in/x_vis")
            x_base = x_base.float()
            x_full = clip["x_full"].float()
            vis_ids = clip.get("vis_ids", torch.arange(10)).long()
            pad_mask = clip.get("pad_mask", torch.zeros(10, dtype=torch.bool)).bool()
            if bool(clip.get("random_mode", False)) or bool(cache.get("random_mode", False)):
                src = clip if ("patterns" in clip) else cache
                x_vis, msm = self._apply_random_mode(x_base, src, global_idx)
            elif bool(clip.get("random_mask", False)):
                x_vis, msm = self._apply_random_mask(x_base, clip, global_idx)
            else:
                x_vis = clip["x_vis"].float()
                msm = clip["masked_sensor_mask"].float()
            return x_vis, x_full, vis_ids, pad_mask, msm, global_idx

        s = s_or_k
        x_full = cache["x_full"][s : s + self.window_len].float()
        vis_ids = cache.get("vis_ids", torch.arange(10)).long()
        pad_mask = cache.get("pad_mask", torch.zeros(10, dtype=torch.bool)).bool()
        if "x_in" in cache:
            x_base = cache["x_in"][s : s + self.window_len].float()
        else:
            x_base = cache["x_vis"][s : s + self.window_len].float()
        if bool(cache.get("random_mode", False)):
            x_vis, msm = self._apply_random_mode(x_base, cache, global_idx)
        elif bool(cache.get("random_mask", False)):
            x_vis, msm = self._apply_random_mask(x_base, cache, global_idx)
        else:
            x_vis = cache["x_vis"][s : s + self.window_len].float()
            msm = cache["masked_sensor_mask"].float()
        return x_vis, x_full, vis_ids, pad_mask, msm, global_idx


class MaskedIMUCacheDataset(Dataset):
    """
    Static-mask cache dataset for AE pretraining.
    Returns: x_vis, x_full, vis_ids, msm
    """

    def __init__(
        self,
        cache_paths: List[str],
        window_len: int = 60,
        stride: int = 30,
        subsample_seed: int = 123,
        cache_keep_ratio: float = 1.0,
        cache_keep_seed: int = 123,
        lru_cache_size: int = 2,
        use_mmap: bool = True,
    ):
        super().__init__()
        assert len(cache_paths) > 0

        self.cache_paths = list(cache_paths)
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.subsample_seed = int(subsample_seed)
        self.cache_keep_ratio = float(cache_keep_ratio)
        self.cache_keep_seed = int(cache_keep_seed)
        self.lru_cache_size = int(lru_cache_size)
        self.use_mmap = bool(use_mmap)
        self._epoch = 0
        self._lru: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

        full_index: List[Tuple[int, int]] = []
        for cid, p in enumerate(self.cache_paths):
            cache = self._load_cache_once(p)
            if isinstance(cache, dict) and ("clips" in cache):
                for k in range(len(cache["clips"])):
                    full_index.append((cid, k))
            else:
                x_vis = cache.get("x_vis")
                if not torch.is_tensor(x_vis):
                    raise ValueError(f"cache missing x_vis tensor: {p}")
                length = int(x_vis.shape[0])
                if length >= self.window_len:
                    for s in range(0, length - self.window_len + 1, self.stride):
                        full_index.append((cid, s))
            del cache
            gc.collect()

        if self.cache_keep_ratio < 1.0:
            by_cid: Dict[int, List[Tuple[int, int]]] = {}
            for item in full_index:
                by_cid.setdefault(item[0], []).append(item)
            rng = random.Random(self.cache_keep_seed)
            full_index = []
            for items in by_cid.values():
                items = items[:]
                rng.shuffle(items)
                keep_n = max(1, int(len(items) * self.cache_keep_ratio))
                full_index.extend(items[:keep_n])

        if not full_index:
            raise ValueError("No training samples found. Check cache content/window_len/stride.")

        self.index = full_index
        x_vis, x_full, _, _ = self._get_item_by_index(0)
        self.K = x_vis.shape[1]
        self.C = x_vis.shape[2]
        assert x_full.shape[1] == 10

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return len(self.index)

    def _load_cache_once(self, path: str) -> Dict[str, Any]:
        if self.use_mmap:
            return torch.load(str(path), map_location="cpu", mmap=True)
        return torch.load(str(path), map_location="cpu")

    def _get_cache(self, cid: int) -> Dict[str, Any]:
        if cid in self._lru:
            cache = self._lru.pop(cid)
            self._lru[cid] = cache
            return cache
        cache = self._load_cache_once(self.cache_paths[cid])
        self._lru[cid] = cache
        while len(self._lru) > self.lru_cache_size:
            self._lru.popitem(last=False)
        return cache

    def _apply_random_mask(self, x_base: torch.Tensor, cache: dict, global_idx: int):
        pool = cache.get("mask_pool", list(range(10)))
        min_mask = int(cache.get("min_mask", 2))
        max_mask = min(int(cache.get("max_mask", 6)), len(pool) - 1)
        seed = (self.subsample_seed * 1000003) + self._epoch * 10007 + int(global_idx)
        rng = random.Random(seed)
        mask_idx = rng.sample(pool, k=rng.randint(min_mask, max_mask))
        x_vis = x_base.clone()
        x_vis[:, mask_idx, :] = 0.0
        msm = torch.zeros(10, dtype=torch.float32)
        msm[mask_idx] = 1.0
        return x_vis, msm

    def __getitem__(self, idx):
        return self._get_item_by_index(idx)

    def _get_item_by_index(self, global_idx: int):
        cid, s_or_k = self.index[global_idx]
        cache = self._get_cache(cid)

        if "clips" in cache:
            clip = cache["clips"][s_or_k]
            x_base = clip.get("x_in", clip.get("x_vis"))
            if x_base is None:
                x_base = clip["x_vis"]
            x_base = x_base.float()
            x_full = clip["x_full"].float()
            vis_ids = clip.get("vis_ids", torch.arange(10)).long()
            if bool(clip.get("random_mask", False)):
                x_vis, msm = self._apply_random_mask(x_base, clip, global_idx)
            else:
                x_vis = clip["x_vis"].float()
                msm = clip["masked_sensor_mask"].float()
            return x_vis, x_full, vis_ids, msm

        s = s_or_k
        x_full = cache["x_full"][s : s + self.window_len].float()
        vis_ids = cache.get("vis_ids", torch.arange(10)).long()
        if "x_in" in cache:
            x_base = cache["x_in"][s : s + self.window_len].float()
        else:
            x_base = cache["x_vis"][s : s + self.window_len].float()
        if bool(cache.get("random_mask", False)):
            x_vis, msm = self._apply_random_mask(x_base, cache, global_idx)
        else:
            x_vis = cache["x_vis"][s : s + self.window_len].float()
            msm = cache["masked_sensor_mask"].float()
        return x_vis, x_full, vis_ids, msm
