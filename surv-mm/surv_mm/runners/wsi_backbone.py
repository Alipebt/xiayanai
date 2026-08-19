from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights, resnet50, ResNet50_Weights

LOGGER = logging.getLogger(__name__)


class CTransPathBackbone(nn.Module):
    """使用 ViT-B/16 作为近似骨干，支持加载 CTransPath 权重。"""

    def __init__(
        self,
        checkpoint: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        use_custom_ckpt = checkpoint is not None and Path(checkpoint).exists()
        weights = None if use_custom_ckpt else ViT_B_16_Weights.DEFAULT
        self.model = vit_b_16(weights=weights)
        self.model.heads = nn.Identity()
        if use_custom_ckpt:
            state_dict = torch.load(checkpoint, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.7020, 0.5468, 0.6965], std=[0.1523, 0.1910, 0.1384]),
            ]
        )

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        features = self.model(images)
        return features

class ConchV15Backbone(nn.Module):
    def __init__(self, device: Optional[torch.device] = None):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        from transformers import AutoModel
        # trust_remote_code=True 用 TITAN 仓库里的自定义代码
        titan = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True)
        # 官方接口：返回 patch encoder + eval_transform :contentReference[oaicite:2]{index=2}
        conch, eval_transform = titan.return_conch()

        self.model = conch.to(self.device).eval()
        # eval_transform: PIL.Image -> Tensor（已经包含 resize / normalize）
        self.preprocess = eval_transform

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        out = self.model(x)

        # 这里不同版本可能会返回 Tensor 或包含 last_hidden_state 的对象
        if isinstance(out, torch.Tensor):
            feats = out
        elif hasattr(out, "last_hidden_state"):
            feats = out.last_hidden_state
        elif isinstance(out, dict) and "last_hidden_state" in out:
            feats = out["last_hidden_state"]
        else:
            raise RuntimeError(f"Unexpected CONCH output type: {type(out)}")

        # 这里我假设第一个 token 是 CLS（ViT 风格），取 CLS 向量做 patch 特征；
        # 如果实际实现不同，你可以打印 feats.shape 自己确认，是 [B, D] 还是 [B, L, D] 再决定是 cls 还是 avg-pool。
        if feats.dim() == 3:
            # [B, L, D] -> [B, D]
            feats = feats[:, 0, :]

        return feats


class CLAMBackbone(nn.Module):
    """CLAM (Clustering-constrained Attention Multiple Instance Learning) 特征提取器
    
    基于注意力机制的多示例学习框架，用于病理图像特征提取。
    支持聚类约束以提高模型的可解释性。
    """
    
    def __init__(
        self,
        checkpoint: Optional[Path] = None,
        device: Optional[torch.device] = None,
        feature_dim: int = 1024,
        attention_dim: int = 256,
        n_clusters: int = 8,
        use_clustering: bool = True,
    ) -> None:
        super().__init__()
        
        # 特征编码器 - 使用ResNet50作为基础
        self.feature_encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.feature_encoder.fc = nn.Identity()  # 移除分类层
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )
        
        # 聚类约束模块
        self.use_clustering = use_clustering
        if use_clustering:
            self.cluster_prototypes = nn.Parameter(
                torch.randn(n_clusters, feature_dim)
            )
            self.cluster_attention = nn.Sequential(
                nn.Linear(feature_dim, attention_dim),
                nn.Tanh(),
                nn.Linear(attention_dim, n_clusters)
            )
        
        # 加载预训练权重
        if checkpoint is not None and Path(checkpoint).exists():
            self._load_checkpoint(checkpoint)
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.eval()
        
        # 自动检测实际特征维度
        self._detect_feature_dimension()
        
        # 图像预处理
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _load_checkpoint(self, checkpoint: Path) -> None:
        """加载预训练权重"""
        state_dict = torch.load(checkpoint, map_location="cpu")
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        
        # 处理权重键名不匹配的情况
        model_state_dict = self.state_dict()
        for key in state_dict:
            if key in model_state_dict:
                model_state_dict[key] = state_dict[key]
        
        self.load_state_dict(model_state_dict, strict=False)
    
    def _detect_feature_dimension(self) -> None:
        """自动检测实际特征维度"""
        # 创建一个测试张量
        test_input = torch.randn(1, 3, 224, 224).to(self.device)
        
        with torch.no_grad():
            test_output = self.feature_encoder(test_input)
            actual_feature_dim = test_output.shape[1]
        
        # 如果实际维度与配置不匹配，调整相关层
        if actual_feature_dim != self.attention[0].in_features:
            LOGGER.warning(f"特征维度不匹配: 实际={actual_feature_dim}, 配置={self.attention[0].in_features}")
            
            # 重新构建注意力机制
            attention_hidden_dim = self.attention[1].out_features if hasattr(self.attention[1], 'out_features') else 256
            self.attention = nn.Sequential(
                nn.Linear(actual_feature_dim, attention_hidden_dim),
                nn.Tanh(),
                nn.Linear(attention_hidden_dim, 1)
            ).to(self.device)
            
            # 如果使用聚类，重新构建聚类模块
            if self.use_clustering:
                n_clusters = getattr(self, 'n_clusters', 8)
                self.cluster_prototypes = nn.Parameter(
                    torch.randn(n_clusters, actual_feature_dim).to(self.device)
                )
                cluster_hidden_dim = self.cluster_attention[1].out_features if hasattr(self.cluster_attention[1], 'out_features') else 256
                self.cluster_attention = nn.Sequential(
                    nn.Linear(actual_feature_dim, cluster_hidden_dim),
                    nn.Tanh(),
                    nn.Linear(cluster_hidden_dim, n_clusters)
                ).to(self.device)
            
            LOGGER.info(f"已调整特征维度为: {actual_feature_dim}")
    
    @torch.no_grad()
    def extract_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """提取图块特征"""
        images = images.to(self.device)
        features = self.feature_encoder(images)  # [B, feature_dim]
        return F.normalize(features, p=2, dim=1)  # L2归一化
    
    @torch.no_grad()
    def compute_attention_weights(self, features: torch.Tensor) -> torch.Tensor:
        """计算注意力权重"""
        # features: [N, feature_dim] N是图块数量
        attention_scores = self.attention(features)  # [N, 1]
        attention_weights = F.softmax(attention_scores, dim=0)  # [N, 1]
        return attention_weights
    
    @torch.no_grad()
    def compute_cluster_weights(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算聚类权重和聚类分配"""
        if not self.use_clustering:
            return torch.zeros(features.shape[0], 1, device=self.device), torch.zeros(features.shape[0], device=self.device, dtype=torch.long)
        
        # 计算到每个聚类原型的相似度
        cluster_similarities = self.cluster_attention(features)  # [N, n_clusters]
        cluster_weights = F.softmax(cluster_similarities, dim=1)  # [N, n_clusters]
        cluster_assignments = torch.argmax(cluster_weights, dim=1)  # [N]
        
        return cluster_weights, cluster_assignments
    
    @torch.no_grad()
    def aggregate_features(
        self, 
        features: torch.Tensor, 
        attention_weights: torch.Tensor,
        cluster_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """聚合图块特征为幻灯片级特征"""
        # 基于注意力的加权平均
        weighted_features = features * attention_weights
        slide_feature = weighted_features.sum(dim=0, keepdim=True)  # [1, feature_dim]
        
        # 如果使用聚类约束，添加聚类信息
        if self.use_clustering and cluster_weights is not None:
            # 计算聚类加权特征
            cluster_features = torch.mm(cluster_weights.T, features)  # [n_clusters, feature_dim]
            cluster_features = F.normalize(cluster_features, p=2, dim=1)
            
            # 将聚类特征与主要特征拼接
            slide_feature = torch.cat([slide_feature, cluster_features.mean(dim=0, keepdim=True)], dim=1)
        
        return slide_feature
    
    @torch.no_grad()
    def forward(self, images: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """前向传播
        
        Args:
            images: 输入图块 [N, C, H, W]
            return_attention: 是否返回注意力权重
            
        Returns:
            幻灯片级特征 [1, feature_dim] 或 [1, feature_dim + n_clusters]
            如果return_attention=True，还返回注意力权重 [N, 1]
        """
        # 提取图块特征
        features = self.extract_patch_features(images)  # [N, feature_dim]
        
        # 计算注意力权重
        attention_weights = self.compute_attention_weights(features)  # [N, 1]
        
        # 计算聚类权重
        cluster_weights, _ = self.compute_cluster_weights(features)
        
        # 聚合特征
        slide_feature = self.aggregate_features(features, attention_weights, cluster_weights)
        
        if return_attention:
            return slide_feature, attention_weights
        return slide_feature
    
    @torch.no_grad()
    def extract_with_details(
        self, 
        images: torch.Tensor
    ) -> dict:
        """提取特征并返回详细信息
        
        Returns:
            dict包含:
            - slide_feature: 幻灯片级特征
            - patch_features: 图块特征
            - attention_weights: 注意力权重
            - cluster_weights: 聚类权重
            - cluster_assignments: 聚类分配
        """
        # 提取图块特征
        features = self.extract_patch_features(images)  # [N, feature_dim]
        
        # 计算各种权重
        attention_weights = self.compute_attention_weights(features)  # [N, 1]
        cluster_weights, cluster_assignments = self.compute_cluster_weights(features)  # [N, n_clusters], [N]
        
        # 聚合特征
        slide_feature = self.aggregate_features(features, attention_weights, cluster_weights)
        
        return {
            "slide_feature": slide_feature,
            "patch_features": features,
            "attention_weights": attention_weights,
            "cluster_weights": cluster_weights,
            "cluster_assignments": cluster_assignments
        }


class CLAMROIExtractor(CLAMBackbone):
    """专门用于提取标注区域(ROI)特征的CLAM变体"""
    
    def __init__(
        self,
        checkpoint: Optional[Path] = None,
        device: Optional[torch.device] = None,
        feature_dim: int = 1024,
        attention_dim: int = 256,
        n_clusters: int = 8,
        roi_size: Tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__(
            checkpoint=checkpoint,
            device=device,
            feature_dim=feature_dim,
            attention_dim=attention_dim,
            n_clusters=n_clusters,
            use_clustering=True,
        )
        
        self.roi_size = roi_size
        self.roi_preprocess = transforms.Compose([
            transforms.Resize(roi_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    @torch.no_grad()
    def extract_roi_features(
        self,
        roi_images: List[torch.Tensor],
        roi_infos: Optional[List[Dict]] = None
    ) -> dict:
        """提取多个ROI区域的特征，支持简单坐标和多边形ROI
        
        Args:
            roi_images: ROI图像列表
            roi_infos: ROI信息列表，包含坐标、多边形信息等
            
        Returns:
            包含各ROI特征的字典
        """
        roi_results = []
        
        for i, roi_img in enumerate(roi_images):
            # 预处理ROI图像
            if roi_img.dim() == 3:
                roi_img = roi_img.unsqueeze(0)  # [1, C, H, W]
            
            # 提取ROI特征
            roi_result = self.extract_with_details(roi_img)
            
            # 添加ROI信息
            if roi_infos is not None and i < len(roi_infos):
                roi_info = roi_infos[i]
                roi_result.update(roi_info)
            else:
                # 默认ROI信息
                roi_result.update({
                    "roi_id": f"roi_{i}",
                    "label": "unknown",
                    "roi_type": "unknown"
                })
            
            roi_results.append(roi_result)
        
        # 聚合所有ROI特征
        all_roi_features = []
        all_attention_weights = []
        roi_weights = []  # 基于ROI属性的权重
        
        for i, result in enumerate(roi_results):
            all_roi_features.append(result["slide_feature"])
            all_attention_weights.append(result["attention_weights"])
            
            # 计算ROI权重（可基于面积、标签等）
            roi_weight = 1.0
            if "area" in result and result["area"] > 0:
                # 基于面积的权重，大ROI可能有更高的权重
                roi_weight = min(1.0, result["area"] / 10000.0)  # 归一化
            
            roi_weights.append(roi_weight)
        
        if all_roi_features:
            # 拼接所有ROI特征
            combined_features = torch.cat(all_roi_features, dim=0)  # [n_rois, feature_dim]
            
            # 计算加权注意力权重
            roi_weights_tensor = torch.tensor(roi_weights, device=self.device).unsqueeze(1)
            attention_weights = torch.cat(all_attention_weights, dim=0)  # [n_rois, 1]
            weighted_attention = attention_weights * roi_weights_tensor
            global_attention = F.softmax(weighted_attention, dim=0)
            
            # 聚合为最终特征
            final_feature = (combined_features * global_attention).sum(dim=0, keepdim=True)
            
            # 计算ROI级别的统计信息
            roi_stats = {
                "n_rois": len(roi_results),
                "roi_types": [r.get("roi_type", "unknown") for r in roi_results],
                "roi_labels": [r.get("label", "unknown") for r in roi_results],
                "roi_areas": [r.get("area", 0) for r in roi_results],
                "roi_centers": [r.get("center", (0, 0)) for r in roi_results]
            }
            
            return {
                "final_feature": final_feature,
                "roi_features": combined_features,
                "roi_attention": global_attention,
                "individual_results": roi_results,
                "roi_stats": roi_stats
            }
        
        return {
            "final_feature": torch.zeros(1, self.feature_dim, device=self.device),
            "roi_stats": {"n_rois": 0}
        }

