from __future__ import annotations

import logging
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch import Tensor
from tqdm import tqdm

from surv_mm.featurizers.ct_3d_backbone import CT3DResNetBackbone
from surv_mm.runners.extract_ct_features import CTVolumeBagLoader

LOGGER = logging.getLogger(__name__)

try:
    from radiomics import featureextractor as rad_featureextractor
except ImportError:  # pragma: no cover - optional dependency
    rad_featureextractor = None  # type: ignore[assignment]


def _sanitize_name(name: str) -> str:
    sanitized = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return sanitized or "value"


def _build_radiomics_columns(keys: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
    mapping: Dict[str, str] = {}
    columns: List[str] = []
    counter: Dict[str, int] = {}
    for key in keys:
        base = _sanitize_name(key)
        if base in counter:
            counter[base] += 1
            base_name = f"{base}_{counter[base]}"
        else:
            counter[base] = 0
            base_name = base
        col_name = f"feat_rad_{base_name}"
        mapping[key] = col_name
        columns.append(col_name)
    return columns, mapping


def _prepare_radiomics_extractor(cfg) -> Optional[object]:
    if not cfg.get("enabled", True):
        return None
    if rad_featureextractor is None:
        raise ImportError("需要安装 pyradiomics 才能提取放射组学特征")
    params = cfg.get("params_yaml")
    settings = cfg.get("settings", {})
    if params:
        extractor = rad_featureextractor.RadiomicsFeatureExtractor(to_absolute_path(params))
    else:
        extractor = rad_featureextractor.RadiomicsFeatureExtractor()
    if settings:
        extractor.settings.update(settings)
    return extractor


def _resolve_nii_path(path: Path) -> Path:
    """
    如果路径是目录，在目录中查找 .nii.gz 或 .nii 文件并返回第一个。
    如果路径是文件，直接返回。
    """
    if path is None:
        return None
    if not path.exists():
        return path
    if path.is_file():
        return path
    nii_files = list(path.glob("*.nii.gz")) + list(path.glob("*.nii"))
    if nii_files:
        return nii_files[0]
    return path


def _extract_radiomics(
    extractor,
    image_path: Path,
    mask_path: Optional[Path],
) -> Dict[str, float]:
    if extractor is None or image_path is None or not image_path.exists():
        return {}
    mask_arg = str(mask_path) if mask_path and mask_path.exists() else None
    if mask_arg is None:
        LOGGER.warning("缺少放射组学 mask，跳过: %s", image_path)
        return {}
    try:
        result = extractor.execute(str(image_path), mask_arg)
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("放射组学提取失败 (%s): %s", image_path, exc)
        return {}
    values = {}
    for key, value in result.items():
        if isinstance(value, (int, float)) and not np.isnan(value):
            values[key] = float(value)
    return values


def _volume_to_3d_tensor(volume: Tensor) -> Tensor:
    """
    Convert slice tensor [T, C, H, W] to 3D volume tensor [1, C, T, H, W].
    """
    if volume.ndim != 4:
        raise ValueError(f"期望 [T, C, H, W]，当前形状 {volume.shape}")
    volume = volume.permute(1, 0, 2, 3)  # [C, T, H, W]
    return volume.unsqueeze(0).contiguous()


@hydra.main(version_base=None, config_path="../../configs/features", config_name="ct_patient_hg")
def main(cfg: DictConfig) -> None:
    # 兼容 cfg 或 cfg.features 两种层级
    if "input" in cfg and "output" in cfg:
        conf = cfg
    elif "features" in cfg and "input" in cfg.features:
        conf = cfg.features
    else:
        raise ValueError("配置需包含 input/output 字段，请检查 Hydra 默认配置")

    input_cfg = conf.input
    output_cfg = conf.output

    ct_index_csv = Path(to_absolute_path(input_cfg.ct_index_csv))
    if not ct_index_csv.exists():
        raise FileNotFoundError(f"CT 索引文件不存在: {ct_index_csv}")

    df = pd.read_csv(ct_index_csv)
    if df.empty:
        raise ValueError("CT 索引文件为空")

    loader_cfg = conf.loader
    ct_loader = CTVolumeBagLoader(
        path_col=loader_cfg.get("path_col", "folder_path"),
        num_slices=loader_cfg.get("num_slices", 64),
        hu_window=tuple(loader_cfg.get("hu_window", [-1000.0, 400.0])),
        image_size=tuple(loader_cfg.get("image_size", [224, 224])),
        in_channels=int(loader_cfg.get("in_channels", 1)),
        to_rgb=bool(loader_cfg.get("to_rgb", False)),
        cache_size=int(loader_cfg.get("cache_size", 4)),
        filter_background=bool(loader_cfg.get("filter_background", True)),
        hu_thresh=float(loader_cfg.get("hu_thresh", -800.0)),
        min_non_air_ratio=float(loader_cfg.get("min_non_air_ratio", 0.01)),
        min_body_ratio=float(loader_cfg.get("min_body_ratio", 0.05)),
        body_hu_thresh=float(loader_cfg.get("body_hu_thresh", -600.0)),
        keep_continuous_body=bool(loader_cfg.get("keep_continuous_body", True)),
    )

    model_cfg = conf.model
    device_str = model_cfg.get("device", None)
    if device_str:
        if device_str.lower() == "cpu":
            device = torch.device("cpu")
        else:
            device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = CT3DResNetBackbone(
        model_name=model_cfg.get("backbone", "r3d_18"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        in_channels=int(loader_cfg.get("in_channels", 1)),
    ).to(device)
    backbone.eval()
    ct_dim = backbone.out_dim
    ct_feature_cols = [f"feat_ct3d_{i:04d}" for i in range(ct_dim)]

    radiomics_cfg = conf.get("radiomics", {})
    extractor = _prepare_radiomics_extractor(radiomics_cfg) if radiomics_cfg else None
    image_col = radiomics_cfg.get("image_col", loader_cfg.get("path_col", "folder_path"))
    mask_col = radiomics_cfg.get("mask_col") if radiomics_cfg else None
    rad_keys: List[str] = []
    rad_columns: List[str] = []
    rad_mapping: Dict[str, str] = {}

    records: List[Dict[str, float]] = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="提取病人级 CT 特征"):
        patient_id = str(row["patient_id"])
        ct_tensor, ok = ct_loader(patient_id, row)
        if not ok or ct_tensor.shape[0] == 0:
            skipped += 1
            continue

        volume = _volume_to_3d_tensor(ct_tensor)
        volume = volume.to(device)

        with torch.no_grad():
            feats = backbone(volume)  # [1, ct_dim]
        ct_feat = feats.squeeze(0).cpu().numpy().astype(np.float32)

        rad_values: Dict[str, float] = {}
        if extractor is not None and image_col in row and mask_col and mask_col in row:
            image_path = Path(str(row[image_col]))
            image_path = _resolve_nii_path(image_path)
            mask_value = row[mask_col]
            mask_path = Path(str(mask_value)) if isinstance(mask_value, str) and mask_value else None
            mask_path = _resolve_nii_path(mask_path) if mask_path else None
            rad_values = _extract_radiomics(extractor, image_path, mask_path)
            if rad_values and not rad_keys:
                rad_keys = sorted(rad_values.keys())
                rad_columns, rad_mapping = _build_radiomics_columns(rad_keys)
                if records:
                    for existing in records:
                        for key in rad_keys:
                            col = rad_mapping[key]
                            existing.setdefault(col, 0.0)
            elif not rad_values:
                LOGGER.debug("未获取到放射组学特征: %s", patient_id)

        if extractor is not None and rad_keys and not rad_values:
            rad_values = {key: 0.0 for key in rad_keys}

        record: Dict[str, float] = OrderedDict()
        record["patient_id"] = patient_id
        for col, value in zip(ct_feature_cols, ct_feat.tolist()):
            record[col] = float(value)

        if rad_keys:
            for key in rad_keys:
                col = rad_mapping[key]
                record[col] = float(rad_values.get(key, 0.0))

        records.append(record)

    if not records:
        raise RuntimeError("没有成功提取任何 CT 病人级特征")

    output_path = Path(to_absolute_path(output_cfg.parquet))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df = pd.DataFrame(records)

    ct_feature_cols = [col for col in feature_df.columns if col.startswith("feat_ct3d_")]
    all_feature_cols = ct_feature_cols + rad_columns

    if all_feature_cols:
        scaler = StandardScaler()
        feature_df[all_feature_cols] = scaler.fit_transform(feature_df[all_feature_cols])
        LOGGER.info("所有特征已标准化 (mean=0, std=1): ct=%d, rad=%d", len(ct_feature_cols), len(rad_columns))

    feature_df.to_parquet(output_path, index=False)
    LOGGER.info(
        "写入病人级 CT 特征: %s (样本=%d, 跳过=%d)",
        output_path,
        len(feature_df),
        skipped,
    )


if __name__ == "__main__":
    main()


