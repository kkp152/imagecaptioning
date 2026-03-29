"""
CNN encoders for image captioning (encoder–decoder / NIC-style).
Aligned with comparative setups using VGG19 and ResNet (50/152) on ImageNet features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class CNNEncoder(nn.Module):
    """Extracts a fixed-size vector from an image; optional linear projection to `embed_dim`."""

    def __init__(
        self,
        backbone: str = "resnet152",
        embed_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.embed_dim = embed_dim

        if self.backbone_name == "vgg19":
            weights = models.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None
            vgg = models.vgg19_bn(weights=weights)
            self.features = vgg.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            feat_dim = 512
        elif self.backbone_name in ("resnet50", "resnet152"):
            if self.backbone_name == "resnet50":
                weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
                resnet = models.resnet50(weights=weights)
            else:
                weights = models.ResNet152_Weights.IMAGENET1K_V1 if pretrained else None
                resnet = models.resnet152(weights=weights)
            self.features = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool,
                resnet.layer1,
                resnet.layer2,
                resnet.layer3,
                resnet.layer4,
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            feat_dim = resnet.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.proj = nn.Linear(feat_dim, embed_dim)
        self._feat_dim = feat_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        images: (B, 3, H, W), normalized like ImageNet.
        Returns: (B, embed_dim) global image embedding for the decoder.
        """
        x = self.features(images)
        x = self.pool(x).flatten(1)
        return self.proj(x)

    @property
    def feature_dim(self) -> int:
        return self._feat_dim
