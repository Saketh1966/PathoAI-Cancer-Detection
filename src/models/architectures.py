"""Model architectures: Baseline CNN, CNN/Transformer backbones, and Attention MIL."""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn

from src.config import get_logger

logger = get_logger("models.architectures")

SUPPORTED_ARCHITECTURES = {
    "baseline_cnn": "BaselinePathologyCNN (4-stage ConvNet baseline)",
    "resnet50": "ResNet-50 (timm)",
    "efficientnet_b0": "EfficientNet-B0 (timm)",
    "densenet121": "DenseNet-121 (timm)",
    "convnext_tiny": "ConvNeXt-Tiny (timm)",
    "vit_tiny_patch16_224": "Vision Transformer ViT-Tiny (timm)",
    "swin_tiny_patch4_window7_224": "Swin Transformer Tiny (timm)",
}


class BaselinePathologyCNN(nn.Module):
    """Lightweight 4-block CNN retained as baseline comparator."""

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward_head(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


class AttentionMIL(nn.Module):
    """Gated Attention Multiple Instance Learning for WSI / multi-patch bags."""

    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = backbone
        self.attention_v = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.head = nn.Linear(feature_dim, num_classes)

    def extract_patch_embeddings(self, patches: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(patches)
            if feats.ndim == 4:
                feats = feats.mean(dim=(2, 3))
            elif feats.ndim == 3:
                feats = feats[:, 0]
            return feats
        return self.backbone(patches)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """bag shape: (N_patches, C, H, W) -> returns (slide_logits [1, K], attn_weights [N_patches])."""
        embeddings = self.extract_patch_embeddings(bag)  # (N, D)
        a_v = self.attention_v(embeddings)
        a_u = self.attention_u(embeddings)
        scores = self.attention_w(a_v * a_u).squeeze(-1)  # (N,)
        weights = torch.softmax(scores, dim=0)
        bag_repr = torch.sum(weights.unsqueeze(-1) * embeddings, dim=0, keepdim=True)
        logits = self.head(bag_repr)
        return logits, weights


def create_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.2,
) -> nn.Module:
    """Instantiate baseline CNN or timm backbone with automatic offline fallback."""
    if architecture == "baseline_cnn":
        return BaselinePathologyCNN(num_classes=num_classes, dropout=drop_rate)

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose from {list(SUPPORTED_ARCHITECTURES)}")

    try:
        return timm.create_model(
            architecture,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
    except Exception as exc:
        if pretrained:
            logger.warning("Pretrained weights load failed for %s (%s); falling back to random init.", architecture, exc)
            return timm.create_model(
                architecture,
                pretrained=False,
                num_classes=num_classes,
                drop_rate=drop_rate,
            )
        raise


def get_target_cam_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Select the appropriate spatial layer for Grad-CAM / Grad-CAM++."""
    if architecture == "baseline_cnn":
        return model.features[-3]  # last Conv2d before AdaptiveAvgPool2d
    if architecture == "resnet50":
        return model.layer4[-1]
    if architecture == "efficientnet_b0":
        return model.conv_head
    if architecture == "densenet121":
        return model.features.denseblock4
    if architecture == "convnext_tiny":
        return model.stages[-1].blocks[-1]
    if hasattr(model, "blocks"):
        return model.blocks[-1].norm1
    # Generic fallback: last Conv2d module
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is not None:
        return last_conv
    return list(model.children())[-2]


def list_supported_architectures() -> dict[str, Any]:
    return dict(SUPPORTED_ARCHITECTURES)
