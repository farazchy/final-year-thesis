"""
simple_cnn.py
-------------
SimpleCNN: A straightforward CNN baseline for forgery detection.

Used as the comparison model in the ablation study:
    Model A: SimpleCNN         — basic ResNet50, classifier only, no SSL, no U-Net
    Model B: ForgeryNet        — ResNet50 + U-Net, no SSL pretraining
    Model C: ForgeryNet+SimCLR — ResNet50 + U-Net + SimCLR (proposed method)

This 3-way comparison demonstrates that:
    1. Adding the U-Net decoder improves localization (A→B)
    2. Adding SimCLR pretraining improves both tasks (B→C)

This directly answers: "How does your method compare to other models?"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SimpleCNN(nn.Module):
    """
    Baseline CNN model for binary forgery classification only.
    No localization head, no SSL pretraining, no U-Net decoder.

    Architecture:
        ResNet50 encoder (ImageNet pretrained, 1-channel adapted)
        → GlobalAvgPool
        → FC(2048→256) → ReLU → Dropout
        → FC(256→2) → classification logits

    The model returns (cls_logits, dummy_mask) to maintain compatibility
    with the training loop. The dummy mask is all zeros.
    """

    def __init__(self):
        super().__init__()

        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Adapt to 1-channel grayscale input
        first_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            first_conv.weight[:] = backbone.conv1.weight.mean(dim=1, keepdim=True)
        backbone.conv1 = first_conv

        # Use ResNet as feature extractor
        self.encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Simple classifier head (no localization)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, 2)
        )

    def forward(self, x: torch.Tensor):
        features = self.encoder(x)
        pooled   = self.pool(features)
        cls_logits = self.classifier(pooled)

        # Return dummy zero mask for compatibility with training loop
        dummy_mask = torch.zeros(
            x.size(0), 1, 224, 224,
            device=x.device, dtype=torch.float32
        )
        return cls_logits, dummy_mask
