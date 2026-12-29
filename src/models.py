"""CNN architectures.

1. FoodCNN  - a VGG-style CNN trained from scratch (shows the core building
              blocks: convolution, batch norm, ReLU, pooling, dropout, global
              average pooling, fully connected classifier).
2. Transfer learning backbones pretrained on ImageNet (ResNet-50,
   EfficientNet-B0, MobileNetV3-Large) with a new classification head.
   Comparing (1) vs (2) is the main experiment of the project.
"""
from __future__ import annotations

import os

# python.org builds of Python on macOS ship without root certificates, which
# breaks downloading pretrained weights. Point OpenSSL at certifi's bundle.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

import torch
import torch.nn as nn
from torchvision import models


def conv_block(in_ch: int, out_ch: int, drop: float) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers followed by 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(drop),
    )


class FoodCNN(nn.Module):
    """From-scratch CNN: 5 conv blocks (32 -> 512 channels) + GAP + MLP head.

    224x224 input -> 7x7x512 feature map -> global average pool -> 512 -> classes.
    ~4.9M parameters.
    """

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256, 512), dropout: float = 0.4):
        super().__init__()
        layers, in_ch = [], 3
        for i, w in enumerate(widths):
            layers.append(conv_block(in_ch, w, drop=0.05 * (i + 1)))
            in_ch = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


ARCHS = ("scratch", "resnet50", "efficientnet_b0", "mobilenet_v3")


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "scratch":
        return FoodCNN(num_classes)

    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, num_classes))
    elif arch == "mobilenet_v3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch {arch!r}; choose from {ARCHS}")
    return m


def head_parameters(model: nn.Module, arch: str):
    """Parameters of the newly added classification head."""
    if arch == "resnet50":
        return model.fc.parameters()
    if arch in ("efficientnet_b0", "mobilenet_v3"):
        return model.classifier.parameters()
    return model.parameters()


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool):
    """Freeze/unfreeze everything except the head (no-op for the scratch CNN)."""
    if arch == "scratch":
        return
    head = {id(p) for p in head_parameters(model, arch)}
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad = trainable


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_checkpoint(path: str, device: torch.device | str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt
