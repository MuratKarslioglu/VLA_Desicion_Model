"""Modeller: hepsi aynı çıktıyı verir, GRID*GRID hücre için bir puan (logit).

Ortak tasarım ("ızgara kafası"):  omurga -> özellik haritası -> GRID x GRID ortalama
havuzlama -> 1x1 evrişim -> 9 puan. Böylece her hücrenin puanı kendi bölgesinin
özelliğinden gelir, modeller adil karşılaştırılır (yalnızca omurga değişir).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import GRID


class GridHead(nn.Module):
    """Özellik haritasını GRID x GRID hücre puanlarına çevirir."""

    def __init__(self, in_channels: int, grid: int = GRID):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.score = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.score(self.pool(features)).flatten(1)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Sıfırdan eğitilen, ~0.1 M parametreli küçük evrişimli ağ (4 blok)."""

    def __init__(self, width: int = 24):
        super().__init__()
        self.backbone = nn.Sequential(
            _block(3, width), _block(width, width * 2), _block(width * 2, width * 4),
            _block(width * 4, width * 4),
        )
        self.head = GridHead(width * 4)

    def forward(self, x):
        return self.head(self.backbone(x))


class TorchvisionGrid(nn.Module):
    """torchvision omurgası + ızgara kafası. name: 'resnet18' | 'mobilenet_v3_small'."""

    def __init__(self, name: str, pretrained: bool = False, freeze_backbone: bool = False):
        super().__init__()
        import torchvision.models as tvm

        if name == "resnet18":
            weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            net = tvm.resnet18(weights=weights)
            self.backbone = nn.Sequential(*list(net.children())[:-2])
            channels = 512
        elif name == "mobilenet_v3_small":
            weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.backbone = tvm.mobilenet_v3_small(weights=weights).features
            channels = 576
        elif name == "efficientnet_b0":
            weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = tvm.efficientnet_b0(weights=weights).features
            channels = 1280
        else:
            raise ValueError(f"bilinmeyen omurga: {name}")
        # torchvision MobileNet/EfficientNet BatchNorm momentum'u 0.01'dir; kısa eğitimde çalışma
        # istatistikleri yakınsamaz ve eval modunda model çöker (eğitim kaybı düşer, doğrulama sabit kalır).
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = 0.1
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = GridHead(channels)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(name: str, pretrained: bool = False, freeze_backbone: bool = False) -> nn.Module:
    """İsimden model kurar. İsimler: small_cnn, resnet18, mobilenet_v3_small, efficientnet_b0."""
    if name == "small_cnn":
        return SmallCNN()
    return TorchvisionGrid(name, pretrained=pretrained, freeze_backbone=freeze_backbone)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
