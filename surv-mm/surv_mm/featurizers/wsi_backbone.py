from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights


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

