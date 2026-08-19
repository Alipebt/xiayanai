from __future__ import annotations

import torch
from torch import nn
from torchvision import models

def _resolve_resnet(model_name: str, pretrained: bool) -> nn.Module:
    if not hasattr(models, model_name):
        raise ValueError(f"不支持的 ResNet 模型: {model_name}")
    constructor = getattr(models, model_name)
    try:
        model = constructor(pretrained=pretrained)  # type: ignore[call-arg]
    except TypeError:
        # torchvision>=0.13 prefers weights kwargs
        weights = "IMAGENET1K_V1" if pretrained else None
        model = constructor(weights=weights)  # type: ignore[call-arg]
    return model


class CTSliceBackbone(nn.Module):
    """2D CNN backbone (ResNet) for slice-level feature extraction."""

    def __init__(
        self,
        model_name: str = "resnet18",
        pretrained: bool = True,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        base_model = _resolve_resnet(model_name, pretrained)

        if in_channels not in {1, 3}:
            raise ValueError("CTSliceBackbone 仅支持 1 或 3 通道输入")

        first_conv: nn.Conv2d = base_model.conv1  # type: ignore[assignment]
        if in_channels != first_conv.in_channels:
            new_conv = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=first_conv.bias is not None,
            )
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = first_conv.weight.sum(dim=1, keepdim=True)
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)
            base_model.conv1 = new_conv  # type: ignore[assignment]

        self.out_dim = base_model.fc.in_features  # type: ignore[attr-defined]
        self.features = nn.Sequential(*list(base_model.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [N, C, H, W]

        Returns:
            Tensor of shape [N, out_dim]
        """
        feats = self.features(x)
        return feats.flatten(1)

