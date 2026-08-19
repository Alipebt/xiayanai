from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from surv_mm.stores.feature_store import FeatureTable

LOGGER = logging.getLogger(__name__)


@dataclass
class ModalFeature:
    modality: str
    feature_dim: int
    dataframe: pd.DataFrame


@dataclass
class ModalBagInfo:
    modality: str
    meta: pd.DataFrame


class MultiModalSurvDataset(Dataset):
    """多模态生存分析数据集，返回零填充特征与掩码。"""

    def __init__(
        self,
        cohort_df: pd.DataFrame,
        feature_tables: Dict[str, FeatureTable],
        modalities: Iterable[str],
        id_col: str = "patient_id",
        time_col: str = "time",
        event_col: str = "event",
        bag_info: Optional[Dict[str, pd.DataFrame]] = None,
        use_fusion: bool = False,
        time_bin_edges: Optional[np.ndarray] = None,
        override_feature_dims: Optional[Dict[str, int]] = None,
        require_complete_modalities: bool = False,
    ) -> None:
        self.cohort_df = cohort_df.reset_index(drop=True)
        # 确保cohort_df的patient_id是字符串类型，并去除.0后缀
        if id_col in self.cohort_df.columns:
            self.cohort_df[id_col] = self.cohort_df[id_col].astype(str).str.strip()
            self.cohort_df[id_col] = self.cohort_df[id_col].str.replace(r'\.0$', '', regex=True)
        self.id_col = id_col
        self.time_col = time_col
        self.event_col = event_col
        self.modalities: List[str] = list(modalities)
        self.use_fusion = use_fusion
        self.require_complete_modalities = require_complete_modalities
        self.time_bin_edges = (
            None if time_bin_edges is None else np.asarray(time_bin_edges, dtype=float)
        )
        if self.time_bin_edges is not None and self.time_bin_edges.size < 2:
            raise ValueError("time_bin_edges 至少需要两个边界")
        self.num_time_bins = (
            None if self.time_bin_edges is None else self.time_bin_edges.size - 1
        )

        self.modal_features: Dict[str, ModalFeature] = {}
        self.modal_bags: Dict[str, ModalBagInfo] = {}
        for modality in self.modalities:
            table = feature_tables.get(modality)
            if table is None:
                df = pd.DataFrame(columns=[id_col])
            else:
                df = table.dataframe.copy()
            if id_col not in df.columns:
                df[id_col] = pd.Series(dtype="object")
            # 确保patient_id列是字符串类型，并去除.0后缀
            if id_col in df.columns:
                df[id_col] = df[id_col].astype(str).str.strip()
                df[id_col] = df[id_col].str.replace(r'\.0$', '', regex=True)
            df = df.set_index(id_col, drop=True)
            # 确保索引是字符串类型，并去除.0后缀
            df.index = df.index.astype(str).str.replace(r'\.0$', '', regex=True)
            feat_cols = [c for c in df.columns if c.startswith("feat_")]
            feature_dim = len(feat_cols)
            if override_feature_dims and modality in override_feature_dims:
                feature_dim = int(override_feature_dims[modality])
            self.modal_features[modality] = ModalFeature(
                modality=modality,
                feature_dim=feature_dim,
                dataframe=df[feat_cols] if feature_dim > 0 else pd.DataFrame(index=df.index),
            )
            if bag_info and modality in bag_info:
                bag_meta = bag_info[modality]
                if self.id_col not in bag_meta.columns:
                    raise ValueError(f"bag 元数据缺少 {self.id_col} 列: {modality}")
                # 确保bag_meta的patient_id是字符串类型，并去除.0后缀
                bag_meta = bag_meta.copy()
                bag_meta[self.id_col] = bag_meta[self.id_col].astype(str).str.strip()
                bag_meta[self.id_col] = bag_meta[self.id_col].str.replace(r'\.0$', '', regex=True)
                meta_indexed = bag_meta.set_index(self.id_col, drop=False)
                # 确保索引是字符串类型，并去除.0后缀
                meta_indexed.index = meta_indexed.index.astype(str).str.replace(r'\.0$', '', regex=True)
                self.modal_bags[modality] = ModalBagInfo(modality=modality, meta=meta_indexed)

        self.feature_dim = sum(m.feature_dim for m in self.modal_features.values())
        
        # 如果要求所有模态完整，则过滤掉缺失模态的患者
        if self.require_complete_modalities:
            self._filter_incomplete_patients()

    def _filter_incomplete_patients(self) -> None:
        """过滤掉任一所需模态缺失的患者"""
        valid_patient_ids = []
        
        for idx in range(len(self.cohort_df)):
            row = self.cohort_df.iloc[idx]
            pid = row[self.id_col]
            pid_str = str(pid).strip().replace('.0', '') if str(pid).strip().endswith('.0') else str(pid).strip()
            
            has_all_modalities = True
            for modality in self.modalities:
                modal_info = self.modal_features[modality]
                
                # 检查 tabular 特征是否存在
                has_dataframe = modal_info.dataframe is not None and not modal_info.dataframe.empty
                if has_dataframe:
                    if isinstance(modal_info.dataframe.index, pd.RangeIndex):
                        index_str = []
                    else:
                        index_str = modal_info.dataframe.index.astype(str).tolist()
                    
                    if pid_str not in index_str:
                        has_tabular = False
                    else:
                        has_tabular = True
                else:
                    has_tabular = False
                
                # 检查 bag 特征是否存在（如果该模态使用 bag）
                if modality in self.modal_bags:
                    bag_meta = self.modal_bags[modality].meta
                    has_bag = pid_str in bag_meta.index
                    # 如果是 bag 模态，则必须有 bag 数据
                    if not has_bag:
                        has_all_modalities = False
                        break
                else:
                    # 如果不是 bag 模态，则必须有 tabular 数据
                    if not has_tabular:
                        has_all_modalities = False
                        break
            
            if has_all_modalities:
                valid_patient_ids.append(pid)
        
        original_count = len(self.cohort_df)
        self.cohort_df = self.cohort_df[self.cohort_df[self.id_col].isin(valid_patient_ids)].reset_index(drop=True)
        filtered_count = len(self.cohort_df)
        
        LOGGER.info(f"模态完整性过滤: {original_count} -> {filtered_count} 患者 "
                   f"(移除了 {original_count - filtered_count} 个缺失模态的患者)")

    def __len__(self) -> int:
        return len(self.cohort_df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | float | str]:
        row = self.cohort_df.iloc[idx]
        pid = row[self.id_col]
        # 确保pid是字符串类型，并去除.0后缀，以便与索引匹配
        pid_str = str(pid).strip().replace('.0', '') if str(pid).strip().endswith('.0') else str(pid).strip()
        mask_values: List[float] = []
        modal_feature_dict: Dict[str, torch.Tensor] = {}
        modal_bag_dict: Dict[str, torch.Tensor] = {}
        ordered_tensors: List[torch.Tensor] = []
        bag_presence: Dict[str, float] = {}
        for modality in self.modalities:
            modal_info = self.modal_features[modality]
            if modal_info.feature_dim == 0:
                feature = torch.zeros(0, dtype=torch.float32)
                mask = 0.0
            else:
                # 将索引转换为字符串进行比较
                has_dataframe = not modal_info.dataframe.empty
                if has_dataframe:
                    index_str = modal_info.dataframe.index.astype(str)
                else:
                    index_str = []
                if has_dataframe and pid_str in index_str:
                    values = modal_info.dataframe.loc[pid_str].to_numpy(dtype=np.float32)
                    feature = torch.from_numpy(values)
                    mask = 1.0
                else:
                    feature = torch.zeros(modal_info.feature_dim, dtype=torch.float32)
                    mask = 0.0
            modal_feature_dict[modality] = feature
            ordered_tensors.append(feature)
            mask_values.append(mask)

            if modality in self.modal_bags:
                bag_meta = self.modal_bags[modality].meta
                bag_tensor, has_data = self._load_bag_tensor(
                    modality,
                    bag_meta,
                    pid_str,
                    modal_info.feature_dim,
                )
                modal_bag_dict[modality] = bag_tensor
                bag_presence[modality] = 1.0 if has_data else 0.0

        mask_tensor = torch.tensor(mask_values, dtype=torch.float32)
        sample: Dict[str, object] = {
            "pid": pid,
            "modal_x": modal_feature_dict,
            "mask": mask_tensor,
            "time": float(row[self.time_col]),
            "event": float(row[self.event_col]),
        }
        if not self.use_fusion:
            if ordered_tensors:
                fused = torch.cat(ordered_tensors, dim=0)
            else:
                fused = torch.zeros(0, dtype=torch.float32)
            sample["x"] = fused
        if self.modal_bags:
            sample["bag"] = modal_bag_dict
        if bag_presence:
            sample["bag_presence"] = bag_presence
        if self.time_bin_edges is not None and self.num_time_bins is not None:
            time_value = float(row[self.time_col])
            internal_edges = self.time_bin_edges[1:-1]
            bin_idx = int(np.searchsorted(internal_edges, time_value, side="right"))
            bin_idx = max(0, min(bin_idx, self.num_time_bins - 1))
            sample["time_bin"] = bin_idx

        return sample

    def _load_bag_tensor(
        self,
        modality: str,
        bag_meta: pd.DataFrame,
        pid_str: str,
        feature_dim: int,
    ) -> Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], bool]:
        # 从 bag_path 读取预提取特征
        if pid_str in bag_meta.index:
            bag_path_series = bag_meta.loc[pid_str, "bag_path"]
            if isinstance(bag_path_series, pd.Series):
                bag_path = bag_path_series.iloc[0]
            else:
                bag_path = bag_path_series
            try:
                bag_data = np.load(bag_path)
                # WSI 使用 "patch_feats"，CT 使用 "slice_feats"
                if "slice_feats" in bag_data:
                    bag_array = bag_data["slice_feats"].astype(np.float32)
                elif "patch_feats" in bag_data:
                    bag_array = bag_data["patch_feats"].astype(np.float32)
                else:
                    # 尝试使用第一个数组
                    keys = list(bag_data.keys())
                    if keys:
                        bag_array = bag_data[keys[0]].astype(np.float32)
                    else:
                        raise KeyError("npz 文件中没有找到特征数组")
                coords_array = None
                if "patch_coords" in bag_data:
                    coords_array = bag_data["patch_coords"].astype(np.float32)
                    if coords_array.shape[0] != bag_array.shape[0]:
                        LOGGER.warning(
                            "坐标数量与特征数量不匹配 (modality=%s, pid=%s)，忽略坐标",
                            modality,
                            pid_str,
                        )
                        coords_array = None
            except FileNotFoundError:
                LOGGER.warning("bag 文件不存在: %s (%s)", bag_path, modality)
                bag_array = np.zeros((0, feature_dim), dtype=np.float32)
                coords_array = None
                has_data = False
            except Exception as exc:
                LOGGER.warning("读取 bag 文件失败: %s (%s): %s", bag_path, modality, exc)
                bag_array = np.zeros((0, feature_dim), dtype=np.float32)
                coords_array = None
                has_data = False
            else:
                has_data = bag_array.size > 0
        else:
            bag_array = np.zeros((0, feature_dim), dtype=np.float32)
            coords_array = None
            has_data = False
        bag_tensor = torch.from_numpy(bag_array)
        if coords_array is not None:
            coord_tensor = torch.from_numpy(coords_array)
            return {"feats": bag_tensor, "coords": coord_tensor}, has_data
        return bag_tensor, has_data

    def modal_dims(self) -> Dict[str, int]:
        return {modality: mf.feature_dim for modality, mf in self.modal_features.items()}


def mm_collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    pids = [item["pid"] for item in batch]
    mask = torch.stack([item["mask"] for item in batch], dim=0)
    times = torch.tensor([item["time"] for item in batch], dtype=torch.float32)
    events = torch.tensor([item["event"] for item in batch], dtype=torch.float32)
    modal_keys = list(batch[0]["modal_x"].keys()) if batch else []
    modal_x = {
        key: torch.stack([item["modal_x"][key] for item in batch], dim=0)
        for key in modal_keys
    }
    batch_dict: Dict[str, object] = {
        "pid": pids,
        "modal_x": modal_x,
        "mask": mask,
        "time": times,
        "event": events,
    }
    if "x" in batch[0]:
        batch_dict["x"] = torch.stack([item["x"] for item in batch], dim=0)
    if batch and "bag" in batch[0]:
        bag_keys = list(batch[0]["bag"].keys())
        bag_data = {
            key: [item["bag"][key] for item in batch]
            for key in bag_keys
        }
        batch_dict["bag"] = bag_data
    if batch and "bag_presence" in batch[0]:
        presence_keys = set()
        for item in batch:
            presence_keys.update(item.get("bag_presence", {}).keys())
        bag_presence = {
            key: torch.tensor(
                [item.get("bag_presence", {}).get(key, 0.0) for item in batch],
                dtype=torch.float32,
            )
            for key in sorted(presence_keys)
        }
        if bag_presence:
            batch_dict["bag_presence"] = bag_presence
    if "time_bin" in batch[0]:
        batch_dict["time_bin"] = torch.tensor(
            [item["time_bin"] for item in batch], dtype=torch.long
        )
    return batch_dict
