from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch import Tensor
from tqdm import tqdm

from surv_mm.featurizers.ct_3d_backbone import CT3DResNetBackbone

LOGGER = logging.getLogger(__name__)

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover - optional dependency
    sitk = None  # type: ignore[assignment]


class CTVolume3DLoader:
    """将 CT 体数据加载为 3D tensor，用于 3D ResNet 特征提取。"""

    def __init__(
        self,
        path_col: str = "folder_path",
        num_slices: int = 64,
        hu_window: tuple[float, float] = (-1000.0, 400.0),
        image_size: tuple[int, int] = (128, 128),
        in_channels: int = 1,
        # 切片筛选参数
        filter_background: bool = True,
        hu_thresh: float = -800.0,
        min_non_air_ratio: float = 0.01,
        min_body_ratio: float = 0.05,
        body_hu_thresh: float = -600.0,
        keep_continuous_body: bool = True,
    ) -> None:
        if sitk is None:
            raise ImportError("SimpleITK is required for CTVolume3DLoader. Please install SimpleITK.")
        self.path_col = path_col
        self.num_slices = int(num_slices)
        self.hu_window = (float(hu_window[0]), float(hu_window[1]))
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.in_channels = int(in_channels)
        
        # 切片筛选参数
        self.filter_background = bool(filter_background)
        self.hu_thresh = float(hu_thresh)
        self.min_non_air_ratio = float(min_non_air_ratio)
        self.min_body_ratio = float(min_body_ratio)
        self.body_hu_thresh = float(body_hu_thresh)
        self.keep_continuous_body = bool(keep_continuous_body)

    def __call__(self, patient_id: str, meta_row: Optional[pd.Series]) -> Tuple[Tensor, bool]:
        """加载患者 CT 数据为 3D tensor。

        Returns:
            (tensor, success): tensor shape [1, C, T, H, W]
        """
        if meta_row is None or self.path_col not in meta_row:
            return self._empty_tensor(), False

        path = Path(str(meta_row[self.path_col]))
        if not path.exists():
            LOGGER.warning("CT 路径不存在: %s (pid=%s)", path, patient_id)
            return self._empty_tensor(), False

        try:
            tensor = self._load_tensor_from_path(path)
            return tensor, True
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("读取 CT 失败 (pid=%s, path=%s): %s", patient_id, path, exc)
            return self._empty_tensor(), False

    def _empty_tensor(self) -> Tensor:
        return torch.zeros(
            (1, self.in_channels, self.num_slices, *self.image_size),
            dtype=torch.float32,
        )

    def _load_tensor_from_path(self, path: Path) -> Tensor:
        volume = self._load_volume(path)
        if volume.size == 0:
            return self._empty_tensor()
        
        # 切片筛选
        if self.filter_background:
            volume = self._filter_background_slices(volume)
            if volume.size == 0:
                LOGGER.warning("筛选后 volume 为空: %s", path)
                return self._empty_tensor()
        
        volume = self._clip_and_normalize(volume)
        volume = self._sample_slices(volume, self.num_slices)
        tensor = self._resize_and_reshape(volume)
        return tensor

    def _load_volume(self, path: Path) -> np.ndarray:
        if path.is_dir():
            return self._read_dicom_series(path)
        suffix = path.suffix.lower()
        if suffix in {".nii", ".nii.gz"}:
            image = sitk.ReadImage(str(path))
            array = sitk.GetArrayFromImage(image)
            return np.asarray(array, dtype=np.float32)
        if suffix == ".npy":
            array = np.load(path)
            return np.asarray(array, dtype=np.float32)
        raise ValueError(f"不支持的 CT 文件格式: {path}")

    def _find_largest_dicom_sequence(self, folder: Path) -> list[str]:
        """找到 DICOM 文件最多的序列。"""
        if not folder.exists():
            raise FileNotFoundError(f"文件夹不存在: {folder}")
        
        ct_folders = sorted(folder.glob("CT__*"))
        if not ct_folders:
            ct_folders = [folder]
        
        best_files: list[str] = []
        best_count = 0
        
        for ct_folder in ct_folders:
            all_dcm_files = list(ct_folder.rglob("*.dcm"))
            if not all_dcm_files:
                continue
            
            # 按 SeriesInstanceUID 分组
            sequence_groups: dict[str, list[str]] = {}
            
            for dcm_file in all_dcm_files:
                try:
                    reader = sitk.ImageFileReader()
                    reader.SetFileName(str(dcm_file))
                    reader.ReadImageInformation()
                    series_uid = reader.GetMetaData("0020|000e") if reader.HasMetaDataKey("0020|000e") else None
                except Exception:
                    series_uid = None
                
                if not series_uid:
                    name_parts = dcm_file.stem.rsplit(".", 1)
                    if len(name_parts) == 2 and name_parts[1].isdigit():
                        series_uid = f"fallback_{name_parts[1]}"
                    else:
                        series_uid = f"fallback_{dcm_file.stem}"
                
                if series_uid not in sequence_groups:
                    sequence_groups[series_uid] = []
                sequence_groups[series_uid].append(str(dcm_file))
            
            for seq_id, files in sequence_groups.items():
                if len(files) > best_count:
                    best_count = len(files)
                    best_files = sorted(files)
        
        if not best_files:
            raise FileNotFoundError(f"未在 {folder} 中找到 DICOM 序列")
        
        return best_files

    def _read_dicom_series(self, folder: Path) -> np.ndarray:
        """读取 DICOM 序列，统一缩放到 512*512。"""
        dicom_files = self._find_largest_dicom_sequence(folder)
        if not dicom_files:
            raise FileNotFoundError(f"未在 {folder} 中找到 DICOM 序列")
        
        arrays = []
        target_size = (512, 512)
        
        for dcm_file in dicom_files:
            try:
                reader = sitk.ImageFileReader()
                reader.SetFileName(str(dcm_file))
                reader.SetGlobalWarningDisplay(False)
                image = reader.Execute()
                
                current_size = image.GetSize()
                if current_size[0] != target_size[1] or current_size[1] != target_size[0]:
                    resampler = sitk.ResampleImageFilter()
                    resampler.SetOutputSize([target_size[1], target_size[0], 1])
                    resampler.SetOutputSpacing(image.GetSpacing())
                    resampler.SetOutputOrigin(image.GetOrigin())
                    resampler.SetOutputDirection(image.GetDirection())
                    resampler.SetInterpolator(sitk.sitkLinear)
                    image = resampler.Execute(image)
                
                array = sitk.GetArrayFromImage(image)
                arrays.append(array)
            except Exception:
                continue
        
        if not arrays:
            raise ValueError(f"无法读取任何 DICOM 文件: {folder}")
        
        volume = np.concatenate(arrays, axis=0)
        return volume.astype(np.float32)

    def _filter_background_slices(self, volume: np.ndarray) -> np.ndarray:
        """过滤纯背景/空气切片。"""
        if volume.size == 0:
            return volume
        
        T, H, W = volume.shape
        valid_indices = []
        
        non_air_ratios = []
        body_ratios = []
        
        for t in range(T):
            slice_hu = volume[t]
            non_air_mask = slice_hu > self.hu_thresh
            non_air_ratios.append(non_air_mask.sum() / non_air_mask.size)
            
            body_mask = slice_hu > self.body_hu_thresh
            body_ratios.append(body_mask.sum() / body_mask.size)
        
        for t in range(T):
            if non_air_ratios[t] >= self.min_non_air_ratio or body_ratios[t] >= self.min_body_ratio:
                valid_indices.append(t)
        
        if not valid_indices:
            LOGGER.warning("所有切片都被过滤，可能阈值设置过严")
            return np.zeros((0, H, W), dtype=volume.dtype)
        
        if self.keep_continuous_body and len(valid_indices) > 0:
            valid_indices = sorted(valid_indices)
            z_min = valid_indices[0]
            z_max = valid_indices[-1]
            refined_indices = []
            for t in range(z_min, z_max + 1):
                if t < T:
                    if non_air_ratios[t] >= self.min_non_air_ratio or body_ratios[t] >= self.min_body_ratio:
                        refined_indices.append(t)
            valid_indices = refined_indices if refined_indices else valid_indices
        
        filtered_volume = volume[valid_indices]
        
        if len(valid_indices) < T:
            LOGGER.debug("切片筛选: %d -> %d (保留 %.1f%%)", T, len(valid_indices), 100.0 * len(valid_indices) / T if T > 0 else 0.0)
        
        return filtered_volume

    def _clip_and_normalize(self, volume: np.ndarray) -> np.ndarray:
        hu_min, hu_max = self.hu_window
        volume = np.clip(volume, hu_min, hu_max)
        denom = max(hu_max - hu_min, 1e-5)
        volume = (volume - hu_min) / denom
        return np.clip(volume, 0.0, 1.0).astype(np.float32)

    def _sample_slices(self, volume: np.ndarray, target: int) -> np.ndarray:
        """采样到目标切片数。"""
        total = volume.shape[0]
        if total == 0:
            return np.zeros((target, *volume.shape[1:]), dtype=np.float32)
        if total >= target:
            indices = np.linspace(0, total - 1, target, dtype=int)
        else:
            reps = int(np.ceil(target / total))
            indices = np.tile(np.arange(total), reps)[:target]
        return volume[indices]

    def _resize_and_reshape(self, volume: np.ndarray) -> Tensor:
        """调整为指定尺寸并reshape为 [1, C, T, H, W]。"""
        tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)  # [1, 1, T, H, W]
        # 对于 5D 张量 (N, C, T, H, W)，size 需要包含所有空间维度 (T, H, W)
        tensor = F.interpolate(
            tensor,
            size=(self.num_slices, *self.image_size),  # (T, H, W)
            mode="trilinear",
            align_corners=False,
        )
        if self.in_channels == 3:
            tensor = tensor.repeat(1, 3, 1, 1, 1)
        return tensor.contiguous()  # [1, C, T, H, W]


def _extract_patient_ct_features_3d(
    patient_id: str,
    ct_loader: CTVolume3DLoader,
    meta_row: pd.Series,
    backbone: CT3DResNetBackbone,
    device: torch.device,
) -> Optional[np.ndarray]:
    """提取单个患者的 CT 3D 特征。

    Returns:
        [D] numpy array of patient-level features, or None if failed
    """
    volume_tensor, has_ct = ct_loader(patient_id, meta_row)
    if not has_ct:
        LOGGER.warning("患者 %s 的 CT 数据加载失败", patient_id)
        return None

    # volume_tensor: [1, C, T, H, W]
    backbone = backbone.to(device)
    with torch.no_grad():
        volume_tensor = volume_tensor.to(device)
        feat = backbone(volume_tensor)  # [1, D]
        feat = feat.squeeze(0).cpu()  # [D]
    
    return feat.numpy().astype(np.float32)


@hydra.main(version_base=None, config_path="../../configs", config_name="features/ct_3d_resnet")
def main(cfg: DictConfig) -> None:
    # 兼容 cfg 或 cfg.features 两种层级
    if "input" in cfg and "output" in cfg:
        conf = cfg
    elif "features" in cfg and "input" in cfg.features:
        conf = cfg.features
    else:
        raise ValueError("配置缺少 input/output 字段，请检查 Hydra 默认配置")

    ct_index_csv = Path(to_absolute_path(conf.input.ct_index_csv))
    output_parquet = Path(to_absolute_path(conf.output.parquet))

    if not ct_index_csv.exists():
        raise FileNotFoundError(f"CT 索引文件不存在: {ct_index_csv}")

    # 读取 CT 索引
    ct_index_df = pd.read_csv(ct_index_csv)
    LOGGER.info("待处理患者数量: %d", len(ct_index_df))

    # 初始化 CT loader
    loader_cfg = conf.loader
    ct_loader = CTVolume3DLoader(
        path_col=loader_cfg.get("path_col", "folder_path"),
        num_slices=loader_cfg.get("num_slices", 64),
        hu_window=tuple(loader_cfg.get("hu_window", [-1000.0, 400.0])),
        image_size=tuple(loader_cfg.get("image_size", [128, 128])),
        in_channels=int(loader_cfg.get("in_channels", 1)),
        # 切片筛选参数
        filter_background=bool(loader_cfg.get("filter_background", True)),
        hu_thresh=float(loader_cfg.get("hu_thresh", -800.0)),
        min_non_air_ratio=float(loader_cfg.get("min_non_air_ratio", 0.01)),
        min_body_ratio=float(loader_cfg.get("min_body_ratio", 0.05)),
        body_hu_thresh=float(loader_cfg.get("body_hu_thresh", -600.0)),
        keep_continuous_body=bool(loader_cfg.get("keep_continuous_body", True)),
    )

    # 初始化 backbone
    model_cfg = conf.model
    device_str = model_cfg.get("device", None)
    if device_str is not None:
        if device_str.lower() == "null" or device_str == "":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    LOGGER.info("使用设备: %s", device)

    backbone = CT3DResNetBackbone(
        model_name=model_cfg.get("model_name", "r3d_18"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        in_channels=int(loader_cfg.get("in_channels", 1)),
    ).to(device)
    backbone.eval()

    # 创建输出目录
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    # 提取特征
    feature_rows: List[List[float]] = []
    failed_patients: List[str] = []

    for _, row in tqdm(ct_index_df.iterrows(), total=len(ct_index_df), desc="提取 CT 3D 特征"):
        patient_id = str(row["patient_id"])
        
        try:
            patient_feat = _extract_patient_ct_features_3d(
                patient_id,
                ct_loader,
                row,
                backbone,
                device,
            )
            if patient_feat is not None:
                feature_rows.append([patient_id, *patient_feat.tolist()])
            else:
                failed_patients.append(patient_id)
        except Exception as exc:
            LOGGER.warning("患者 %s 的特征提取失败: %s", patient_id, exc)
            failed_patients.append(patient_id)
            continue

    # 保存特征
    if feature_rows:
        feature_dim = len(feature_rows[0]) - 1
        columns = ["patient_id", *[f"feat_ct_{i:03d}" for i in range(feature_dim)]]
        df = pd.DataFrame(feature_rows, columns=columns)
        df.to_parquet(output_parquet, index=False)
        LOGGER.info("CT 3D 特征写入 %s，共 %d 名患者", output_parquet, len(df))
    else:
        LOGGER.warning("没有特征可写入")

    if failed_patients:
        LOGGER.warning("失败患者数量: %d", len(failed_patients))

    LOGGER.info("CT 3D 特征提取完成，成功: %d, 失败: %d", len(feature_rows), len(failed_patients))


if __name__ == "__main__":
    main()