from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn
from torchvision.models import video as video_models


# ---------------------------------------------------------------------------
# 3D ResNet-50 building blocks
# ---------------------------------------------------------------------------

def _conv1x1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv3d:
    """1×1×1 convolution."""
    return nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def _conv3x3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv3d:
    """3×3×3 convolution with padding."""
    return nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class Bottleneck3D(nn.Module):
    """3D version of the ResNet bottleneck block (used in ResNet-50/101/152)."""

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.conv1 = _conv1x1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = _conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = _conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class R3D50(nn.Module):
    """3D ResNet-50 backbone, built purely with PyTorch (no extra dependencies).

    Architecture follows torchvision's video ResNet stem pattern so it is
    compatible with :class:`CT3DResNetBackbone`.
    """

    def __init__(self, in_channels: int = 3, pretrained_2d: bool = True) -> None:
        super().__init__()
        self._inplanes = 64

        # Stem -- same temporal-spatial pattern as torchvision r3d_18
        self.stem = nn.Sequential(
            nn.Conv3d(
                in_channels, 64,
                kernel_size=(3, 7, 7),
                stride=(1, 2, 2),
                padding=(1, 3, 3),
                bias=False,
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )

        # Bottleneck stages: [3, 4, 6, 3]
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Dummy ``fc`` so CT3DResNetBackbone can read ``fc.in_features``
        self.fc = nn.Identity()
        self.fc.in_features = 512 * Bottleneck3D.expansion  # 2048

        self._init_weights()

        if pretrained_2d:
            self._inflate_from_2d()

    # ------------------------------------------------------------------
    # Layer construction
    # ------------------------------------------------------------------

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample: Optional[nn.Module] = None
        if stride != 1 or self._inplanes != planes * Bottleneck3D.expansion:
            downsample = nn.Sequential(
                _conv1x1x1(self._inplanes, planes * Bottleneck3D.expansion, stride),
                nn.BatchNorm3d(planes * Bottleneck3D.expansion),
            )

        layers: List[nn.Module] = [
            Bottleneck3D(self._inplanes, planes, stride, downsample),
        ]
        self._inplanes = planes * Bottleneck3D.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck3D(self._inplanes, planes))

        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------
    # 2D → 3D weight inflation (ImageNet pretrained)
    # ------------------------------------------------------------------

    def _inflate_from_2d(self) -> None:
        """Inflate ImageNet-pretrained 2D ResNet-50 weights into 3D.

        Strategy
        --------
        * 1×1 conv [O, I, 1, 1]  → add a temporal singleton dim [O, I, 1, 1, 1].
        * 3×3 conv [O, I, 3, 3]  → replicate along temporal dim and divide.
        * Stem conv [64, 3, 7, 7] → inflate then average RGB channels if the
          model expects single-channel input.
        * BatchNorm params (1-D) transfer directly.
        """
        try:
            from torchvision.models import resnet50, ResNet50_Weights
        except ImportError:
            return

        try:
            state_2d = resnet50(weights=ResNet50_Weights.DEFAULT).state_dict()
        except Exception:
            return

        own_state = self.state_dict()
        state_3d: dict[str, torch.Tensor] = {}

        for k2d, v2d in state_2d.items():
            if k2d.startswith("fc."):
                continue

            # conv1 / bn1 → stem
            k3d = k2d.replace("conv1.", "stem.0.").replace("bn1.", "stem.1.")
            if k3d not in own_state:
                continue

            target = own_state[k3d]

            # --- inflate 2D conv kernel → 3D ---
            if v2d.ndim == 4 and target.ndim == 5:          # [O, I, H, W] → [O, I, T, H, W]
                v2d = v2d.unsqueeze(2)                       # add temporal singleton
                if target.shape[2] > 1:
                    v2d = v2d.repeat(1, 1, target.shape[2], 1, 1) / target.shape[2]

            # --- RGB → single-channel (stem only) ---
            if k3d == "stem.0.weight" and v2d.shape[1] != target.shape[1]:
                v2d = v2d.mean(dim=1, keepdim=True)

            state_3d[k3d] = v2d

        self.load_state_dict(state_3d, strict=False)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape ``[B, C, T, H, W]``.

        Returns:
            Tensor of shape ``[B, 2048]``.
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return x.flatten(1)


# ---------------------------------------------------------------------------
# Backbone resolver (unchanged for torchvision models, extended for r3d_50)
# ---------------------------------------------------------------------------

def _resolve_video_backbone(model_name: str, pretrained: bool, in_channels: int = 1) -> nn.Module:
    # --- custom 3D ResNet-50 ---
    if model_name == "r3d_50":
        return R3D50(in_channels=in_channels, pretrained_2d=pretrained)

    # --- torchvision video models (r3d_18 / mc3_18 / r2plus1d_18) ---
    if not hasattr(video_models, model_name):
        raise ValueError(f"不支持的 3D ResNet 模型: {model_name}")
    constructor = getattr(video_models, model_name)
    weights = None
    if pretrained:
        weights_attr = f"{model_name.upper()}_WEIGHTS"
        if hasattr(video_models, weights_attr):
            weights_enum = getattr(video_models, weights_attr)
            weights = getattr(weights_enum, "DEFAULT", None)
    try:
        if weights is not None:
            model = constructor(weights=weights)
        else:
            model = constructor(weights=None)
    except TypeError:
        model = constructor(pretrained=pretrained)
    return model


class CT3DResNetBackbone(nn.Module):
    """3D ResNet backbone for patient-level CT volume encoding.

    Supports ``r3d_18``, ``mc3_18``, ``r2plus1d_18`` (torchvision) and
    ``r3d_50`` (custom, pure PyTorch).
    """

    def __init__(
        self,
        model_name: str = "r3d_18",
        pretrained: bool = True,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        base_model = _resolve_video_backbone(model_name, pretrained, in_channels=in_channels)

        if in_channels not in {1, 3}:
            raise ValueError("CT3DResNetBackbone 仅支持 1 或 3 通道输入")

        first_conv: nn.Conv3d = base_model.stem[0]  # type: ignore[index]
        if in_channels != first_conv.in_channels:
            new_conv = nn.Conv3d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=first_conv.bias is not None,
            )
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    new_conv.weight[:] = first_conv.weight.mean(dim=1, keepdim=True)
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)
            base_model.stem[0] = new_conv  # type: ignore[index]

        self.out_dim = base_model.fc.in_features  # type: ignore[attr-defined]
        self.features = nn.Sequential(
            base_model.stem,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4,
            base_model.avgpool,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, C, T, H, W]

        Returns:
            Tensor of shape [B, out_dim]
        """
        feats = self.features(x)
        return feats.flatten(1)
