from __future__ import annotations

import logging
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from surv_mm.featurizers.ct_backbone import CTSliceBackbone

LOGGER = logging.getLogger(__name__)

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover - optional dependency
    sitk = None  # type: ignore[assignment]


class CTVolumeBagLoader:
    """将 CT 体数据动态转换为固定形状的 slice bag（仅用于特征提取）。"""

    def __init__(
        self,
        path_col: str = "folder_path",
        num_slices: int = 64,
        hu_window: tuple[float, float] = (-1000.0, 400.0),
        image_size: tuple[int, int] = (224, 224),
        in_channels: int = 1,
        to_rgb: bool = False,
        cache_size: int = 8,
        # 切片筛选参数
        filter_background: bool = True,
        hu_thresh: float = -800.0,  # 非空气像素阈值
        min_non_air_ratio: float = 0.01,  # 非空气像素比例阈值（1%）
        min_body_ratio: float = 0.05,  # 身体区域比例阈值（5%）
        body_hu_thresh: float = -600.0,  # 身体区域 HU 阈值
        keep_continuous_body: bool = True,  # 是否只保留连续身体区域
    ) -> None:
        if sitk is None:
            raise ImportError("SimpleITK is required for CTVolumeBagLoader. Please install SimpleITK.")
        self.path_col = path_col
        self.num_slices = int(num_slices)
        self.hu_window = (float(hu_window[0]), float(hu_window[1]))
        self.image_size = (int(image_size[0]), int(image_size[1]))
        channels = 3 if to_rgb else int(in_channels)
        if channels not in {1, 3}:
            raise ValueError("CTVolumeBagLoader 仅支持 1 或 3 通道输入")
        self.in_channels = channels
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[str, Tensor] = OrderedDict()
        
        # 切片筛选参数
        self.filter_background = bool(filter_background)
        self.hu_thresh = float(hu_thresh)
        self.min_non_air_ratio = float(min_non_air_ratio)
        self.min_body_ratio = float(min_body_ratio)
        self.body_hu_thresh = float(body_hu_thresh)
        self.keep_continuous_body = bool(keep_continuous_body)

    def __call__(self, patient_id: str, meta_row: Optional[pd.Series]) -> Tuple[Tensor, bool]:
        if meta_row is None or self.path_col not in meta_row:
            return self._empty_tensor(), False

        path = Path(str(meta_row[self.path_col]))
        if not path.exists():
            LOGGER.warning("CT 路径不存在: %s (pid=%s)", path, patient_id)
            return self._empty_tensor(), False

        cache_key = f"{patient_id}:{path}"
        if cache_key in self._cache:
            tensor = self._cache[cache_key].clone()
            self._cache.move_to_end(cache_key)
            return tensor, True

        try:
            tensor = self._load_tensor_from_path(path)
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("读取 CT 失败 (pid=%s, path=%s): %s", patient_id, path, exc)
            return self._empty_tensor(), False

        self._cache_tensor(cache_key, tensor)
        return tensor.clone(), True

    def _cache_tensor(self, key: str, tensor: Tensor) -> None:
        if self.cache_size <= 0:
            return
        self._cache[key] = tensor.detach().cpu()
        self._cache.move_to_end(key)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _empty_tensor(self) -> Tensor:
        return torch.zeros(
            (self.num_slices, self.in_channels, *self.image_size),
            dtype=torch.float32,
        )

    def _load_tensor_from_path(self, path: Path) -> Tensor:
        volume = self._load_volume(path)
        if volume.size == 0:
            return self._empty_tensor()
        
        # 在归一化前进行切片筛选（使用原始 HU 值）
        if self.filter_background:
            volume = self._filter_background_slices(volume)
            if volume.size == 0:
                LOGGER.warning("筛选后 volume 为空: %s", path)
                return self._empty_tensor()
        
        volume = self._clip_and_normalize(volume)
        volume = self._sample_slices(volume, self.num_slices)
        tensor = self._resize_and_stack(volume)
        return tensor

    def _load_volume(self, path: Path) -> np.ndarray:
        if path.is_dir():
            nii_files = list(path.glob("*.nii.gz")) + list(path.glob("*.nii"))
            if nii_files:
                LOGGER.debug("在目录 %s 中找到 %d 个 nii 文件，优先使用", path, len(nii_files))
                image = sitk.ReadImage(str(nii_files[0]))
                array = sitk.GetArrayFromImage(image)
                return np.asarray(array, dtype=np.float32)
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
        """
        找到 DICOM 文件最多的序列。
        
        规则：
        1. 如果文件夹下有多个 CT__* 子文件夹，选择 DICOM 最多的那个
        2. 如果 CT__* 文件夹内有多个序列（通过 .1.dcm, .2.dcm 等区分），选择文件最多的序列
        
        Returns:
            DICOM 文件路径列表
        """
        if not folder.exists():
            raise FileNotFoundError(f"文件夹不存在: {folder}")
        
        # 查找所有 CT__* 文件夹
        ct_folders = sorted(folder.glob("CT__*"))
        if not ct_folders:
            # 如果没有 CT__* 文件夹，直接在当前文件夹查找
            LOGGER.debug("未找到 CT__* 文件夹，在当前文件夹查找: %s", folder)
            ct_folders = [folder]
        else:
            LOGGER.debug("找到 %d 个 CT__* 文件夹: %s", len(ct_folders), [str(f) for f in ct_folders])
        
        best_files: list[str] = []
        best_count = 0
        best_ct_folder = None
        
        for ct_folder in ct_folders:
            # 在当前 CT__* 文件夹内递归查找所有 .dcm 文件
            all_dcm_files = list(ct_folder.rglob("*.dcm"))
            if not all_dcm_files:
                LOGGER.debug("文件夹 %s 中没有找到 .dcm 文件", ct_folder)
                continue
            
            LOGGER.debug("在 %s 中找到 %d 个 .dcm 文件", ct_folder, len(all_dcm_files))
            
            # 按 DICOM SeriesInstanceUID 分组（最准确的方法）
            # 如果无法读取 SeriesInstanceUID，回退到文件名模式
            sequence_groups: dict[str, list[str]] = {}
            
            for dcm_file in all_dcm_files:
                try:
                    # 尝试使用 SimpleITK 读取 SeriesInstanceUID（不需要读取像素数据，速度快）
                    reader = sitk.ImageFileReader()
                    reader.SetFileName(str(dcm_file))
                    reader.ReadImageInformation()
                    if reader.HasMetaDataKey("0020|000e"):
                        series_uid = reader.GetMetaData("0020|000e")
                    else:
                        series_uid = None
                except Exception:
                    series_uid = None
                
                if not series_uid:
                    # 如果无法读取 SeriesInstanceUID，回退到文件名模式
                    name_parts = dcm_file.stem.rsplit(".", 1)
                    if len(name_parts) == 2 and name_parts[1].isdigit():
                        # 文件名格式：xxx.数字.dcm
                        series_uid = f"fallback_{name_parts[1]}"
                    else:
                        # 文件名不是 .数字.dcm 格式，使用文件名本身
                        series_uid = f"fallback_{dcm_file.stem}"
                
                if series_uid not in sequence_groups:
                    sequence_groups[series_uid] = []
                sequence_groups[series_uid].append(str(dcm_file))
            
            # 选择文件最多的序列
            for seq_id, files in sequence_groups.items():
                if len(files) > best_count:
                    best_count = len(files)
                    best_files = sorted(files)  # 排序以保证顺序一致
                    best_ct_folder = ct_folder
        
        if not best_files:
            # 提供更详细的错误信息
            if ct_folders:
                folder_list = ", ".join([str(f) for f in ct_folders])
                raise FileNotFoundError(
                    f"未在 {folder} 中找到任何 DICOM 文件。"
                    f"已检查的文件夹: {folder_list}"
                )
            else:
                raise FileNotFoundError(f"未在 {folder} 中找到任何 DICOM 文件或 CT__* 文件夹")
        
        LOGGER.debug("选择序列: %s (共 %d 个文件)", best_ct_folder, best_count)
        return best_files

    def _read_dicom_series(self, folder: Path) -> np.ndarray:
        """
        读取 DICOM 序列，自动选择文件最多的序列。
        逐个读取并统一缩放到 512*512，处理切片尺寸不一致的情况。
        """
        dicom_files = self._find_largest_dicom_sequence(folder)
        if not dicom_files:
            raise FileNotFoundError(f"未在 {folder} 中找到 DICOM 序列")
        
        arrays = []
        target_size = (512, 512)  # 统一缩放到 512*512
        
        for dcm_file in dicom_files:
            try:
                reader = sitk.ImageFileReader()
                reader.SetFileName(str(dcm_file))
                reader.SetGlobalWarningDisplay(False)
                image = reader.Execute()
                
                # 获取当前尺寸
                current_size = image.GetSize()  # (width, height, depth)
                
                # 如果尺寸不是 512*512，进行缩放
                if current_size[0] != target_size[1] or current_size[1] != target_size[0]:
                    resampler = sitk.ResampleImageFilter()
                    resampler.SetOutputSize([target_size[1], target_size[0], 1])  # [width, height, depth]
                    resampler.SetOutputSpacing(image.GetSpacing())
                    resampler.SetOutputOrigin(image.GetOrigin())
                    resampler.SetOutputDirection(image.GetDirection())
                    resampler.SetInterpolator(sitk.sitkLinear)
                    image = resampler.Execute(image)
                
                array = sitk.GetArrayFromImage(image)
                arrays.append(array)
            except Exception as file_exc:
                LOGGER.debug("跳过无法读取的文件 %s: %s", dcm_file, str(file_exc)[:100])
                continue
        
        if not arrays:
            raise ValueError(f"无法读取任何 DICOM 文件: {folder}")
        
        # 堆叠所有切片
        volume = np.concatenate(arrays, axis=0)
        return volume.astype(np.float32)

    def _filter_background_slices(self, volume: np.ndarray) -> np.ndarray:
        """
        过滤纯背景/空气切片，保留有效身体区域。
        
        实现策略：
        1. 非空气像素比例过滤：统计每张 slice 中非空气像素占比
        2. 身体轮廓面积过滤：统计身体区域占比
        3. 连续身体区域：只保留连续的身体区域范围
        
        Args:
            volume: [T, H, W] numpy array，原始 HU 值
            
        Returns:
            筛选后的 volume [T', H, W]，T' <= T
        """
        if volume.size == 0:
            return volume
        
        T, H, W = volume.shape
        valid_indices = []
        
        # 方法1：非空气像素比例过滤
        non_air_ratios = []
        for t in range(T):
            slice_hu = volume[t]  # [H, W]
            # 统计非空气像素（HU > hu_thresh）
            non_air_mask = slice_hu > self.hu_thresh
            ratio = non_air_mask.sum() / non_air_mask.size
            non_air_ratios.append(ratio)
        
        # 方法2：身体轮廓面积过滤
        body_ratios = []
        for t in range(T):
            slice_hu = volume[t]
            # 统计身体区域（HU > body_hu_thresh，通常是软组织以上）
            body_mask = slice_hu > self.body_hu_thresh
            ratio = body_mask.sum() / body_mask.size
            body_ratios.append(ratio)
        
        # 综合判断：非空气比例或身体比例满足阈值
        for t in range(T):
            if non_air_ratios[t] >= self.min_non_air_ratio or body_ratios[t] >= self.min_body_ratio:
                valid_indices.append(t)
        
        if not valid_indices:
            # 如果没有有效切片，返回空数组
            LOGGER.warning("所有切片都被过滤，可能阈值设置过严")
            return np.zeros((0, H, W), dtype=volume.dtype)
        
        # 方法3：只保留连续身体区域
        if self.keep_continuous_body and len(valid_indices) > 0:
            valid_indices = sorted(valid_indices)
            # 找到连续区域的最小和最大索引
            z_min = valid_indices[0]
            z_max = valid_indices[-1]
            # 在连续范围内，再次应用筛选（只保留范围内的有效切片）
            # 这样可以既保证连续性（自动砍掉头尾），又去掉中间无效切片
            refined_indices = []
            for t in range(z_min, z_max + 1):
                if t < T:
                    # 再次检查是否满足阈值（在连续范围内）
                    if non_air_ratios[t] >= self.min_non_air_ratio or body_ratios[t] >= self.min_body_ratio:
                        refined_indices.append(t)
            valid_indices = refined_indices if refined_indices else valid_indices
        
        filtered_volume = volume[valid_indices]
        
        if len(valid_indices) < T:
            LOGGER.debug(
                "切片筛选: %d -> %d (保留 %.1f%%)",
                T,
                len(valid_indices),
                100.0 * len(valid_indices) / T if T > 0 else 0.0,
            )
        
        return filtered_volume

    def _clip_and_normalize(self, volume: np.ndarray) -> np.ndarray:
        hu_min, hu_max = self.hu_window
        volume = np.clip(volume, hu_min, hu_max)
        denom = max(hu_max - hu_min, 1e-5)
        volume = (volume - hu_min) / denom
        return np.clip(volume, 0.0, 1.0).astype(np.float32)

    def _sample_slices(self, volume: np.ndarray, target: int) -> np.ndarray:
        total = volume.shape[0]
        if total == 0:
            return np.zeros((target, *volume.shape[1:]), dtype=np.float32)
        if total >= target:
            indices = np.linspace(0, total - 1, target, dtype=int)
        else:
            reps = int(np.ceil(target / total))
            indices = np.tile(np.arange(total), reps)[:target]
        return volume[indices]

    def _resize_and_stack(self, volume: np.ndarray) -> Tensor:
        tensor = torch.from_numpy(volume).unsqueeze(1)  # [T,1,H,W]
        tensor = F.interpolate(
            tensor,
            size=self.image_size,
            mode="bilinear",
            align_corners=False,
        )
        if self.in_channels == 3:
            tensor = tensor.repeat(1, 3, 1, 1)
        return tensor.contiguous()


class CTSliceDataset(Dataset):
    """Dataset for CT slices."""

    def __init__(self, slice_tensor: torch.Tensor) -> None:
        """
        Args:
            slice_tensor: [T, C, H, W] tensor of CT slices
        """
        self.slice_tensor = slice_tensor

    def __len__(self) -> int:
        return self.slice_tensor.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.slice_tensor[idx]  # [C, H, W]


def _extract_patient_ct_features(
    patient_id: str,
    ct_loader: CTVolumeBagLoader,
    meta_row: pd.Series,
    backbone: CTSliceBackbone,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Optional[np.ndarray]:
    """
    提取单个患者的 CT slice 特征。

    Returns:
        [T, D] numpy array of slice features, or None if failed
    """
    # 加载 CT volume 并转换为 slice bag
    slice_bag, has_ct = ct_loader(patient_id, meta_row)
    if not has_ct:
        LOGGER.warning("患者 %s 的 CT 数据加载失败", patient_id)
        return None

    # slice_bag: [T, C, H, W]
    T = slice_bag.shape[0]
    if T == 0:
        LOGGER.warning("患者 %s 的 CT slice bag 为空", patient_id)
        return None

    # 创建 Dataset 和 DataLoader
    dataset = CTSliceDataset(slice_bag)
    pin_memory = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # 提取特征
    feats = []
    backbone = backbone.to(device)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            feat = backbone(batch)  # [B, D]
            feats.append(feat.cpu())
    
    if not feats:
        return None
    
    features = torch.cat(feats, dim=0)  # [T, D]
    return features.numpy().astype(np.float32)


@hydra.main(version_base=None, config_path="../../configs", config_name="features/ct_resnet18")
def main(cfg: DictConfig) -> None:
    # 兼容 cfg 或 cfg.features 两种层级
    if "input" in cfg and "output" in cfg:
        conf = cfg
    elif "features" in cfg and "input" in cfg.features:
        conf = cfg.features
    else:
        raise ValueError("配置缺少 input/output 字段，请检查 Hydra 默认配置")

    ct_index_csv = Path(to_absolute_path(conf.input.ct_index_csv))
    output_bag_dir = Path(to_absolute_path(conf.output.bag_dir))
    output_bag_meta = Path(to_absolute_path(conf.output.bag_meta))
    output_pooled_parquet = (
        Path(to_absolute_path(conf.output.pooled_parquet))
        if conf.output.get("pooled_parquet")
        else None
    )

    if not ct_index_csv.exists():
        raise FileNotFoundError(f"CT 索引文件不存在: {ct_index_csv}")

    # 读取 CT 索引
    ct_index_df = pd.read_csv(ct_index_csv)
    LOGGER.info("待处理患者数量: %d", len(ct_index_df))

    # 初始化 CT loader
    loader_cfg = conf.loader
    ct_loader = CTVolumeBagLoader(
        path_col=loader_cfg.get("path_col", "folder_path"),
        num_slices=loader_cfg.get("num_slices", 64),
        hu_window=tuple(loader_cfg.get("hu_window", [-1000.0, 400.0])),
        image_size=tuple(loader_cfg.get("image_size", [224, 224])),
        in_channels=int(loader_cfg.get("in_channels", 1)),
        to_rgb=bool(loader_cfg.get("to_rgb", False)),
        cache_size=int(loader_cfg.get("cache_size", 0)),  # 特征提取时不需要缓存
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

    backbone = CTSliceBackbone(
        model_name=model_cfg.get("model_name", "resnet18"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        in_channels=int(loader_cfg.get("in_channels", 1)),
    ).to(device)
    backbone.eval()

    batch_size = model_cfg.get("batch_size", 64)
    num_workers = model_cfg.get("num_workers", 4)

    # 创建输出目录
    output_bag_dir.mkdir(parents=True, exist_ok=True)

    # 提取特征
    bag_records: List[Dict[str, object]] = []
    pooled_rows: List[List[float]] = []
    save_pooled = output_pooled_parquet is not None

    for _, row in tqdm(ct_index_df.iterrows(), total=len(ct_index_df), desc="提取 CT 特征"):
        patient_id = str(row["patient_id"])
        
        try:
            slice_feats = _extract_patient_ct_features(
                patient_id,
                ct_loader,
                row,
                backbone,
                device,
                batch_size,
                num_workers,
            )
            if slice_feats is None:
                continue

            # 保存 bag 特征
            bag_path = output_bag_dir / f"{patient_id}.npz"
            np.savez_compressed(bag_path, slice_feats=slice_feats)
            bag_records.append(
                {
                    "patient_id": patient_id,
                    "bag_path": str(bag_path),
                    "n_slices": int(slice_feats.shape[0]),
                }
            )

            # 如果配置了保存聚合特征，计算并保存
            if save_pooled:
                # 使用简单的 mean pooling（训练时会用 attention MIL）
                pooled_vec = slice_feats.mean(axis=0).astype(np.float32)
                pooled_rows.append([patient_id, *pooled_vec.tolist()])

        except Exception as exc:
            LOGGER.warning("患者 %s 的特征提取失败: %s", patient_id, exc)
            continue

    # 保存 bag 元数据
    if bag_records:
        bag_meta_df = pd.DataFrame(bag_records)
        output_bag_meta.parent.mkdir(parents=True, exist_ok=True)
        bag_meta_df.to_parquet(output_bag_meta, index=False)
        LOGGER.info("CT bag 元数据写入 %s，共 %d 名患者", output_bag_meta, len(bag_meta_df))
    else:
        LOGGER.warning("没有 bag 元数据可写入")

    # 保存聚合特征
    if save_pooled and pooled_rows:
        output_pooled_parquet.parent.mkdir(parents=True, exist_ok=True)
        feature_dim = len(pooled_rows[0]) - 1
        columns = ["patient_id", *[f"feat_ct_{i:03d}" for i in range(feature_dim)]]
        pooled_df = pd.DataFrame(pooled_rows, columns=columns)

        scaler = StandardScaler()
        feat_cols = [c for c in pooled_df.columns if c != "patient_id"]
        pooled_df[feat_cols] = scaler.fit_transform(pooled_df[feat_cols])
        LOGGER.info("CT 聚合特征已标准化 (mean=0, std=1)")

        pooled_df.to_parquet(output_pooled_parquet, index=False)
        LOGGER.info("CT 聚合特征写入 %s，共 %d 名患者", output_pooled_parquet, len(pooled_df))

    LOGGER.info("CT 特征提取完成，共处理 %d 名患者", len(bag_records))


if __name__ == "__main__":
    main()

