"""
model.py
--------
Architecture: ForgeryNet
    - Encoder:          ResNet50 (pretrained on ImageNet, adapted for 1-channel grayscale)
    - Projection Head:  SimCLR-style MLP (used during SSL pretraining only)
    - Classifier Head:  FC layer for real/fake binary classification
    - Decoder Head:     U-Net-style skip-connection decoder for forgery localization

Training stages:
    Stage 1 (pretrain.py):  use_projection_head=True  → encoder + projection head
    Stage 2 (train.py):     use_projection_head=False → encoder + classifier + decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ---------------------------------------------------------------------------
# SimCLR Projection Head
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """
    Maps pooled encoder features (2048-dim) to a lower-dimensional
    space (128-dim) where the NT-Xent contrastive loss is computed.

    Architecture follows SimCLR paper: two-layer MLP with BN and ReLU.
    This head is DISCARDED after pretraining; only the encoder is kept.
    """

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# U-Net Style Decoder (Forgery Localization)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Double conv block used in U-Net decoder path."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDecoder(nn.Module):
    """
    U-Net-style decoder that takes skip connections from the ResNet encoder
    and progressively upsamples to produce a full-resolution forgery mask.

    Input feature map sizes (from ResNet50 with 224x224 input):
        layer1: (256,  56, 56)
        layer2: (512,  28, 28)
        layer3: (1024, 14, 14)
        layer4: (2048,  7,  7)   ← bottleneck input to decoder

    Output: (1, 224, 224) logit mask
    """

    def __init__(self):
        super().__init__()

        # Upsampling blocks: each doubles spatial resolution
        self.up4 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)   # 7  → 14
        self.conv4 = ConvBlock(1024 + 1024, 512)                              # skip from layer3

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)     # 14 → 28
        self.conv3 = ConvBlock(256 + 512, 256)                                # skip from layer2

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)     # 28 → 56
        self.conv2 = ConvBlock(128 + 256, 128)                                # skip from layer1

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)      # 56 → 112
        self.conv1 = ConvBlock(64, 64)

        self.up0 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)       # 112 → 224
        self.conv0 = ConvBlock(32, 32)

        self.output_conv = nn.Conv2d(32, 1, kernel_size=1)                    # → (1, 224, 224)

    def forward(self, f4, f3, f2, f1):
        """
        Args:
            f4: (B, 2048,  7,  7) — ResNet layer4 output (bottleneck)
            f3: (B, 1024, 14, 14) — ResNet layer3 output
            f2: (B,  512, 28, 28) — ResNet layer2 output
            f1: (B,  256, 56, 56) — ResNet layer1 output
        Returns:
            mask_logits: (B, 1, 224, 224)
        """
        x = self.up4(f4)
        x = torch.cat([x, f3], dim=1)
        x = self.conv4(x)

        x = self.up3(x)
        x = torch.cat([x, f2], dim=1)
        x = self.conv3(x)

        x = self.up2(x)
        x = torch.cat([x, f1], dim=1)
        x = self.conv2(x)

        x = self.up1(x)
        x = self.conv1(x)

        x = self.up0(x)
        x = self.conv0(x)

        return self.output_conv(x)


# ---------------------------------------------------------------------------
# Main Model: ForgeryNet
# ---------------------------------------------------------------------------

class ForgeryNet(nn.Module):
    """
    Dual-task forgery detection and localization network.

    Two operational modes:
        pretrain mode  (use_projection_head=True):
            forward(x) → projected_embedding (B, 128)
            Used with SimCLR NT-Xent loss.

        finetune mode  (use_projection_head=False):
            forward(x) → cls_logits (B, 2), mask_logits (B, 1, 224, 224)
            Used with CrossEntropy + BCE loss.
    """

    def __init__(self, use_projection_head: bool = False):
        super().__init__()
        self.use_projection_head = use_projection_head

        # ---- Encoder: ResNet50 backbone ----
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Adapt first conv: 3-channel → 1-channel (grayscale medical images)
        # Weight initialization: average the 3 channel weights
        first_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            first_conv.weight[:] = backbone.conv1.weight.mean(dim=1, keepdim=True)
        backbone.conv1 = first_conv

        # Separate encoder into stages to extract skip connections
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )                           # → (B,  64, 56, 56)

        self.layer1 = backbone.layer1   # → (B, 256, 56, 56)
        self.layer2 = backbone.layer2   # → (B, 512, 28, 28)
        self.layer3 = backbone.layer3   # → (B, 1024,14, 14)
        self.layer4 = backbone.layer4   # → (B, 2048, 7,  7)

        self.pool = nn.AdaptiveAvgPool2d(1)  # → (B, 2048, 1, 1)

        # ---- SimCLR Projection Head (pretraining only) ----
        self.projection_head = ProjectionHead(in_dim=2048, hidden_dim=512, out_dim=128)

        # ---- Classifier Head (finetune) ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 2)
        )

        # ---- U-Net Decoder Head (finetune) ----
        self.decoder = UNetDecoder()

    def encode(self, x: torch.Tensor):
        """
        Extract hierarchical features from all ResNet stages.
        Returns tuple: (f1, f2, f3, f4, pooled)
        """
        x = self.stem(x)
        f1 = self.layer1(x)    # (B,  256, 56, 56)
        f2 = self.layer2(f1)   # (B,  512, 28, 28)
        f3 = self.layer3(f2)   # (B, 1024, 14, 14)
        f4 = self.layer4(f3)   # (B, 2048,  7,  7)
        pooled = self.pool(f4).flatten(1)  # (B, 2048)
        return f1, f2, f3, f4, pooled

    def forward(self, x: torch.Tensor):
        f1, f2, f3, f4, pooled = self.encode(x)

        if self.use_projection_head:
            # Pretraining: return L2-normalized projection for NT-Xent loss
            z = self.projection_head(pooled)
            z = F.normalize(z, dim=1)
            return z
        else:
            # Fine-tuning: return classification logits + localization mask
            cls_logits = self.classifier(pooled)
            mask_logits = self.decoder(f4, f3, f2, f1)  # (B, 1, 224, 224)
            return cls_logits, mask_logits

    def load_pretrained_encoder(self, checkpoint_path: str, device: torch.device):
        """
        Load only the encoder weights from a SimCLR pretrained checkpoint.
        Projection head weights are ignored (they are discarded after pretraining).
        """
        state_dict = torch.load(checkpoint_path, map_location=device)

        # Filter: keep only encoder-related keys
        encoder_keys = [k for k in state_dict.keys()
                        if k.startswith(('stem.', 'layer1.', 'layer2.', 'layer3.', 'layer4.'))]

        encoder_state = {k: state_dict[k] for k in encoder_keys}

        missing, unexpected = self.load_state_dict(encoder_state, strict=False)
        print(f"[load_pretrained_encoder] Loaded {len(encoder_keys)} encoder weight tensors")
        if missing:
            print(f"  Missing keys (will use random init): {len(missing)} — classifier, decoder heads")
        return self
