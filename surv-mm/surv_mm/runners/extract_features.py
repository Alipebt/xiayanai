from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from PIL import Image
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from surv_mm.featurizers.wsi_backbone import CTransPathBackbone, ConchV15Backbone

LOGGER = logging.getLogger(__name__)


class TileDataset(Dataset):
    def __init__(self, tile_paths: List[Path], preprocess) -> None:
        self.tile_paths = tile_paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.tile_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.tile_paths[idx]
        image = Image.open(path).convert("RGB")
        return self.preprocess(image)


def _extract_slide(
    save_ind: int,
    tile_paths: List[Path],
    backbone: CTransPathBackbone,
    batch_size: int,
    num_workers: int,
) -> torch.Tensor:
    dataset = TileDataset(tile_paths, backbone.preprocess)
    if len(dataset) == 0:
        raise ValueError(f"切片 {save_ind} 未找到任何瓦片")
    # 如果使用 GPU，pin_memory 可以加速数据传输
    pin_memory = backbone.device.type == "cuda"
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    feats = []
    with torch.no_grad():
        for batch in loader:
            # 在 GPU 上计算，最后统一移到 CPU
            feat = backbone(batch)
            feats.append(feat.cpu())
    features = torch.cat(feats, dim=0)
    return features


def _collect_tile_paths(tiles_dir: Path, save_ind: int) -> List[Path]:
    pattern = f"{save_ind}_*.jpg"
    return sorted(tiles_dir.glob(pattern))


def _load_tile_coord_lookup(csv_path: Path) -> Dict[str, Tuple[float, float]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"瓦片坐标文件不存在: {csv_path}")
    df = pd.read_csv(csv_path)
    required_cols = {"filename", "x_level0", "y_level0"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"瓦片坐标文件缺少列: {missing}")
    lookup: Dict[str, Tuple[float, float]] = {}
    for _, row in df.iterrows():
        filename = str(row["filename"])
        lookup[filename] = (float(row["x_level0"]), float(row["y_level0"]))
    return lookup


def _parse_coords_from_name(filename: str) -> Optional[Tuple[float, float]]:
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    try:
        return float(parts[1]), float(parts[2])
    except ValueError:
        return None


@hydra.main(version_base=None, config_path="../../configs", config_name="features/wsi_ctranspath")
def main(cfg: DictConfig) -> None:
    # 兼容 cfg 或 cfg.features 两种层级
    if "input" in cfg and "output" in cfg:
        conf = cfg
    elif "features" in cfg and "input" in cfg.features:
        conf = cfg.features
    else:
        raise ValueError("配置缺少 input/output 字段，请检查 Hydra 默认配置")

    tiles_dir = Path(to_absolute_path(conf.input.tiles_dir))
    metadata_csv = Path(to_absolute_path(conf.input.metadata_csv))
    patient_map_excel = Path(to_absolute_path(conf.input.patient_map_excel))
    bag_dir = (
        Path(to_absolute_path(conf.output.bag_dir))
        if conf.output.get("bag_dir")
        else None
    )
    bag_meta_path = (
        Path(to_absolute_path(conf.output.bag_meta))
        if conf.output.get("bag_meta")
        else None
    )

    if not tiles_dir.exists():
        raise FileNotFoundError(f"瓦片目录不存在: {tiles_dir}")
    slide_df = pd.read_csv(metadata_csv)
    slide_df["slide_key"] = slide_df[conf.input.slide_id_col].str.replace(".mrxs", "", regex=False)
    if not patient_map_excel.exists():
        raise FileNotFoundError(f"未找到病理号映射: {patient_map_excel}")
    patient_df = pd.read_excel(patient_map_excel)
    patient_df["slide_key"] = patient_df["slide_name"].astype(str)

    merged = slide_df.merge(patient_df[["slide_key", "extracted_id"]], on="slide_key", how="left")
    merged = merged.dropna(subset=["extracted_id"])
    LOGGER.info("待处理切片数量: %d", len(merged))

    coord_lookup = None
    coord_csv = conf.input.get("tile_coord_csv")
    if coord_csv:
        coord_lookup = _load_tile_coord_lookup(Path(to_absolute_path(coord_csv)))

    model_cfg = conf.model
    backbone_name = model_cfg.get("backbone", "ctranspath")
    
    # 设备配置：优先使用配置中的 device，否则自动检测
    device_str = model_cfg.get("device", None)
    if device_str is not None:
        if device_str.lower() == "null" or device_str == "":
            # 自动检测
            if torch.cuda.is_available():
                device = torch.device("cuda")
                LOGGER.info("检测到 CUDA，使用 GPU 加速特征提取 (自动选择)")
            else:
                device = torch.device("cpu")
                LOGGER.info("未检测到 CUDA，使用 CPU 提取特征")
        else:
            # 手动指定设备，支持 cuda, cuda:0, cuda:1 等
            device = torch.device(device_str)
            if device.type == "cuda":
                gpu_id = device.index if device.index is not None else 0
                LOGGER.info("使用 GPU %d 加速特征提取: %s", gpu_id, device)
            else:
                LOGGER.info("使用 %s 提取特征", device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        LOGGER.info("检测到 CUDA，使用 GPU 0 加速特征提取 (自动选择)")
    else:
        device = torch.device("cpu")
        LOGGER.info("未检测到 CUDA，使用 CPU 提取特征")

    if backbone_name == "ctranspath":
        checkpoint = None
        if model_cfg.get("checkpoint"):
            checkpoint = Path(to_absolute_path(model_cfg.checkpoint))
        backbone = CTransPathBackbone(checkpoint=checkpoint, device=device)
    elif backbone_name in {"titan_conch", "conch_v15"}:
        backbone = ConchV15Backbone(device=device)
    else:
        raise ValueError(f"未知的 WSI backbone: {backbone_name}")
    batch_size = conf.model.get("batch_size", 64)
    num_workers = conf.model.get("num_workers", 4)

    if bag_dir is not None:
        bag_dir.mkdir(parents=True, exist_ok=True)

    patient_patch_features: Dict[str, List[np.ndarray]] = defaultdict(list)
    patient_patch_coords: Dict[str, List[np.ndarray]] = defaultdict(list)
    patient_coord_valid: Dict[str, bool] = defaultdict(lambda: True)

    for _, row in tqdm(merged.iterrows(), total=len(merged), desc="提取切片特征"):
        save_ind = int(row["save_ind"])
        tile_paths = _collect_tile_paths(tiles_dir, save_ind)
        if not tile_paths:
            LOGGER.warning("切片 %s 未找到瓦片，跳过", row[conf.input.slide_id_col])
            continue
        slide_coords: List[Tuple[float, float]] = []
        coords_missing = False
        if coord_lookup is not None:
            for path in tile_paths:
                coord = coord_lookup.get(path.name)
                if coord is None:
                    coord = _parse_coords_from_name(path.name)
                if coord is None:
                    coords_missing = True
                    coord = (0.0, 0.0)
                slide_coords.append(coord)
        patch_tensor = _extract_slide(
            save_ind,
            tile_paths,
            backbone,
            batch_size,
            num_workers,
        ).cpu()
        patch_array = patch_tensor.numpy().astype(np.float32)
        patient_id = str(int(row["extracted_id"]))
        patient_patch_features[patient_id].append(patch_array)
        if coord_lookup is not None:
            if not coords_missing and slide_coords:
                coords_array = np.asarray(slide_coords, dtype=np.float32)
                patient_patch_coords[patient_id].append(coords_array)
            else:
                patient_coord_valid[patient_id] = False

    # Patch 采样配置
    sampling_cfg = conf.get("sampling", {}) if isinstance(conf.get("sampling"), dict) else {}
    max_patches = sampling_cfg.get("max_patches", None)
    sampling_strategy = sampling_cfg.get("strategy", "random").lower()  # random 或 first
    sampling_seed = sampling_cfg.get("seed", 42)
    
    if max_patches is not None and max_patches > 0:
        LOGGER.info("启用 patch 采样: max_patches=%d, strategy=%s, seed=%d", 
                   max_patches, sampling_strategy, sampling_seed)
        random.seed(sampling_seed)
        np.random.seed(sampling_seed)
    else:
        LOGGER.info("不限制 patch 数量，使用所有 patch")

    bag_records: List[Dict[str, object]] = []

    for patient_id, arrays in patient_patch_features.items():
        if not arrays:
            continue
        stacked = np.concatenate(arrays, axis=0)
        if stacked.size == 0:
            LOGGER.warning("患者 %s 的 patch 特征为空，跳过", patient_id)
            continue
        stacked_coords = None
        if coord_lookup is not None:
            coord_arrays = patient_patch_coords.get(patient_id, [])
            if patient_coord_valid.get(patient_id, True) and coord_arrays:
                stacked_coords = np.concatenate(coord_arrays, axis=0).astype(np.float32)
                if stacked_coords.shape[0] != stacked.shape[0]:
                    LOGGER.warning("患者 %s 坐标数量与特征数量不匹配，忽略坐标", patient_id)
                    stacked_coords = None
            elif not patient_coord_valid.get(patient_id, True):
                LOGGER.warning("患者 %s 的瓦片坐标缺失，退回到特征 kNN", patient_id)
        
        # 如果配置了 max_patches，进行采样或截取
        if max_patches is not None and max_patches > 0:
            n_patches = stacked.shape[0]
            if n_patches > max_patches:
                if sampling_strategy == "random":
                    # 随机采样
                    indices = np.random.choice(n_patches, size=max_patches, replace=False)
                    indices = np.sort(indices)  # 保持顺序，便于调试
                    stacked = stacked[indices]
                    if stacked_coords is not None:
                        stacked_coords = stacked_coords[indices]
                    LOGGER.debug("患者 %s: 从 %d 个 patch 中随机采样 %d 个", 
                               patient_id, n_patches, max_patches)
                elif sampling_strategy == "first":
                    # 截取前 N 个
                    stacked = stacked[:max_patches]
                    if stacked_coords is not None:
                        stacked_coords = stacked_coords[:max_patches]
                    LOGGER.debug("患者 %s: 从 %d 个 patch 中截取前 %d 个", 
                               patient_id, n_patches, max_patches)
                else:
                    raise ValueError(f"不支持的采样策略: {sampling_strategy}，支持: random, first")
        if bag_dir is not None:
            bag_path = bag_dir / f"{patient_id}.npz"
            if stacked_coords is not None:
                np.savez_compressed(bag_path, patch_feats=stacked, patch_coords=stacked_coords)
            else:
                np.savez_compressed(bag_path, patch_feats=stacked)
            bag_records.append(
                {
                    "patient_id": patient_id,
                    "bag_path": str(bag_path),
                    "n_patches": int(stacked.shape[0]),
                }
            )

    if bag_records and bag_meta_path is not None:
        bag_meta_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(bag_records).to_parquet(bag_meta_path, index=False)
        LOGGER.info("WSI bag 元数据写入 %s，共 %d 名患者", bag_meta_path, len(bag_records))
    elif bag_meta_path is not None:
        LOGGER.warning("bag 元数据为空，跳过写入 %s", bag_meta_path)

    if bag_dir is not None:
        LOGGER.info("bag 特征已生成，共 %d 名患者", len(bag_records))
    elif bag_dir is None:
        LOGGER.warning("未配置 bag_dir，未保存任何特征")


if __name__ == "__main__":
    main()
