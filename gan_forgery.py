"""
gan_forgery.py
--------------
Trains a patch-level DCGAN on real chest X-ray patches, then uses
the trained generator to create AI-generated forgeries.

This is the core implementation behind "AI-Generated Medical Image Forgery"
in the thesis title. The GAN learns the distribution of real X-ray tissue
texture, then generates synthetic patches that are inserted into real images
as realistic-looking forgeries.

Pipeline:
    1. Extract random 64x64 patches from real X-ray images
    2. Train a DCGAN (Generator + Discriminator) on those patches
    3. Use the trained Generator to produce AI-generated patches
    4. Paste AI patches into real images at random locations
    5. Save forged images + binary masks to dataset/fake_ai/ and dataset/masks_ai/

Usage:
    python gan_forgery.py \
        --real_dir dataset/real \
        --output_dir dataset \
        --gan_epochs 100 \
        --num_forgeries 500
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Patch Dataset (for GAN training — no labels needed)
# ---------------------------------------------------------------------------

class PatchDataset(Dataset):
    """
    Extracts random 64x64 patches from real X-ray images.
    Used to train the patch GAN discriminator on real tissue texture.
    """

    def __init__(self, real_dir: str, patch_size: int = 64, patches_per_image: int = 8):
        self.real_dir       = Path(real_dir)
        self.patch_size     = patch_size
        self.patches_per_image = patches_per_image

        self.image_paths = sorted(self.real_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {real_dir}")

        print(f"[PatchDataset] {len(self.image_paths)} images "
              f"× {patches_per_image} patches = "
              f"{len(self.image_paths)*patches_per_image} total patches")

    def __len__(self):
        return len(self.image_paths) * self.patches_per_image

    def __getitem__(self, idx):
        img_idx  = idx // self.patches_per_image
        img_path = self.image_paths[img_idx]

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        ps   = self.patch_size

        # Random crop
        if h > ps and w > ps:
            top  = random.randint(0, h - ps)
            left = random.randint(0, w - ps)
            patch = img[top:top+ps, left:left+ps]
        else:
            patch = cv2.resize(img, (ps, ps))

        # Normalize to [-1, 1] for GAN training (tanh output)
        patch = patch.astype("float32") / 127.5 - 1.0
        return torch.tensor(patch).unsqueeze(0)  # (1, 64, 64)


# ---------------------------------------------------------------------------
# DCGAN Architecture
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """
    DCGAN Generator: maps latent noise vector → 64×64 grayscale patch.
    Architecture follows Radford et al. (2015) DCGAN paper.
    """

    def __init__(self, latent_dim: int = 100, ngf: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

        # Input: (latent_dim, 1, 1) → output: (1, 64, 64)
        self.net = nn.Sequential(
            # (latent_dim) → (ngf*8, 4, 4)
            nn.ConvTranspose2d(latent_dim, ngf*8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf*8),
            nn.ReLU(inplace=True),

            # → (ngf*4, 8, 8)
            nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf*4),
            nn.ReLU(inplace=True),

            # → (ngf*2, 16, 16)
            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf*2),
            nn.ReLU(inplace=True),

            # → (ngf, 32, 32)
            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),

            # → (1, 64, 64)
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False),
            nn.Tanh()  # output in [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    def generate_patches(self, n: int, device: torch.device) -> torch.Tensor:
        """Generate n patches. Returns tensor (n, 1, 64, 64) in [-1,1]."""
        z = torch.randn(n, self.latent_dim, 1, 1, device=device)
        with torch.no_grad():
            return self(z)


class Discriminator(nn.Module):
    """
    DCGAN Discriminator: classifies 64×64 patch as real or generated.
    Uses spectral normalization for training stability.
    """

    def __init__(self, ndf: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            # (1, 64, 64) → (ndf, 32, 32)
            nn.utils.spectral_norm(
                nn.Conv2d(1, ndf, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),

            # → (ndf*2, 16, 16)
            nn.utils.spectral_norm(
                nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(ndf*2),
            nn.LeakyReLU(0.2, inplace=True),

            # → (ndf*4, 8, 8)
            nn.utils.spectral_norm(
                nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(ndf*4),
            nn.LeakyReLU(0.2, inplace=True),

            # → (ndf*8, 4, 4)
            nn.utils.spectral_norm(
                nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(ndf*8),
            nn.LeakyReLU(0.2, inplace=True),

            # → (1, 1, 1)
            nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


# ---------------------------------------------------------------------------
# GAN Training
# ---------------------------------------------------------------------------

def weights_init(m):
    """Initialize weights as per DCGAN paper."""
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif 'BatchNorm' in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def train_gan(real_dir: str,
              epochs: int,
              batch_size: int,
              latent_dim: int,
              device: torch.device,
              out_dir: Path) -> Generator:
    """
    Train the DCGAN on real X-ray patches.
    Returns the trained Generator.
    """

    dataset = PatchDataset(real_dir, patch_size=64, patches_per_image=10)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=0, drop_last=True)

    G = Generator(latent_dim=latent_dim).to(device)
    D = Discriminator().to(device)

    G.apply(weights_init)
    D.apply(weights_init)

    # Separate optimizers for G and D (standard GAN practice)
    opt_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

    criterion = nn.BCEWithLogitsLoss()

    g_losses, d_losses = [], []

    print(f"\n[GAN] Training for {epochs} epochs on {len(dataset)} patches...")
    print(f"[GAN] Device: {device}")

    for epoch in range(epochs):
        g_running, d_running = 0.0, 0.0

        for real_patches in tqdm(loader, desc=f"GAN Epoch {epoch+1}/{epochs}", leave=False):
            real_patches = real_patches.to(device)
            B = real_patches.size(0)

            real_labels = torch.ones(B,  device=device) * 0.9  # label smoothing
            fake_labels = torch.zeros(B, device=device)

            # ---- Train Discriminator ----
            opt_D.zero_grad()

            # Real patches
            d_real = D(real_patches)
            loss_d_real = criterion(d_real, real_labels)

            # Fake patches from generator
            z = torch.randn(B, latent_dim, 1, 1, device=device)
            fake_patches = G(z).detach()
            d_fake = D(fake_patches)
            loss_d_fake = criterion(d_fake, fake_labels)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_D.step()

            # ---- Train Generator ----
            opt_G.zero_grad()

            z = torch.randn(B, latent_dim, 1, 1, device=device)
            fake_patches = G(z)
            d_fake_for_g = D(fake_patches)
            # Generator wants discriminator to think fakes are real
            loss_g = criterion(d_fake_for_g, torch.ones(B, device=device))

            loss_g.backward()
            opt_G.step()

            g_running += loss_g.item()
            d_running += loss_d.item()

        avg_g = g_running / len(loader)
        avg_d = d_running / len(loader)
        g_losses.append(avg_g)
        d_losses.append(avg_d)

        print(f"  Epoch {epoch+1:3d}/{epochs}: G_loss={avg_g:.4f}, D_loss={avg_d:.4f}")

    # Save trained generator
    torch.save(G.state_dict(), out_dir / "patch_generator.pt")
    print(f"\n[GAN] Generator saved to {out_dir}/patch_generator.pt")

    # Plot GAN losses
    plt.figure(figsize=(9, 5))
    plt.plot(g_losses, label="Generator Loss",     color='blue')
    plt.plot(d_losses, label="Discriminator Loss", color='red')
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("DCGAN Training Loss")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "gan_training_loss.png", dpi=150)
    plt.close()

    # Save sample generated patches for inspection
    G.eval()
    sample_patches = G.generate_patches(16, device)
    sample_patches = ((sample_patches + 1) / 2 * 255).clamp(0, 255)
    sample_patches = sample_patches.cpu().numpy().astype(np.uint8)

    grid = np.zeros((4*64, 4*64), dtype=np.uint8)
    for i in range(4):
        for j in range(4):
            grid[i*64:(i+1)*64, j*64:(j+1)*64] = sample_patches[i*4+j, 0]
    cv2.imwrite(str(out_dir / "gan_sample_patches.png"), grid)
    print(f"[GAN] Sample patches saved to {out_dir}/gan_sample_patches.png")

    return G


# ---------------------------------------------------------------------------
# AI Forgery Generation
# ---------------------------------------------------------------------------

def generate_ai_forgeries(generator: Generator,
                           real_dir: str,
                           output_dir: Path,
                           num_forgeries: int,
                           device: torch.device,
                           seed: int = 42):
    """
    Uses the trained GAN generator to create AI-generated forgeries.

    For each real image:
      1. Generate a synthetic patch using the GAN
      2. Select a random location in the image
      3. Resize and paste the AI patch with blending
      4. Save forged image + binary mask

    Output:
        output_dir/fake_ai/   — AI-forged images
        output_dir/masks_ai/  — corresponding binary masks
    """

    random.seed(seed)
    np.random.seed(seed)

    real_dir  = Path(real_dir)
    fake_dir  = output_dir / "fake_ai"
    mask_dir  = output_dir / "masks_ai"
    fake_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(real_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No images in {real_dir}")

    chosen = image_paths[:min(num_forgeries, len(image_paths))]
    generator.eval()

    print(f"\n[AI Forgery] Generating {len(chosen)} AI-forged images...")

    for idx, img_path in enumerate(tqdm(chosen, desc="AI forgeries")):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape

        # Generate an AI patch
        z = torch.randn(1, generator.latent_dim, 1, 1, device=device)
        with torch.no_grad():
            ai_patch = generator(z)  # (1, 1, 64, 64) in [-1, 1]

        # Convert to uint8 [0, 255]
        ai_patch_np = ((ai_patch[0, 0].cpu().numpy() + 1) / 2 * 255)
        ai_patch_np = np.clip(ai_patch_np, 0, 255).astype(np.uint8)

        # Random patch placement size (20-40% of image)
        patch_h = random.randint(max(30, h//5), max(50, h//3))
        patch_w = random.randint(max(30, w//5), max(50, w//3))

        # Resize AI patch to desired placement size
        ai_resized = cv2.resize(ai_patch_np, (patch_w, patch_h),
                                interpolation=cv2.INTER_LINEAR)

        # Histogram match the AI patch to look consistent with the host image
        ai_resized = _histogram_match(ai_resized, img)

        # Random placement location
        dst_y = random.randint(0, h - patch_h)
        dst_x = random.randint(0, w - patch_w)

        # Blend AI patch into image
        forged = img.copy()
        alpha  = random.uniform(0.75, 0.95)
        target = forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w].astype(np.float32)
        ai_f   = ai_resized.astype(np.float32)
        blended = np.clip(alpha*ai_f + (1-alpha)*target, 0, 255).astype(np.uint8)

        # Soft edges: apply slight blur at boundary for realism
        if random.random() < 0.5:
            blended = cv2.GaussianBlur(blended, (3, 3), 0)

        forged[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = blended

        # Create binary mask
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[dst_y:dst_y+patch_h, dst_x:dst_x+patch_w] = 255

        # Save
        name = img_path.name
        cv2.imwrite(str(fake_dir / name), forged)
        cv2.imwrite(str(mask_dir / name), mask)

    print(f"[AI Forgery] Done! {len(chosen)} forgeries saved.")
    print(f"  fake_ai/  → {fake_dir}")
    print(f"  masks_ai/ → {mask_dir}")


def _histogram_match(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match histogram of source to reference for realistic blending."""
    src_hist, _ = np.histogram(source.flatten(),    256, [0, 256])
    ref_hist, _ = np.histogram(reference.flatten(), 256, [0, 256])
    src_cdf = src_hist.cumsum().astype(np.float64)
    ref_cdf = ref_hist.cumsum().astype(np.float64)
    src_cdf /= src_cdf[-1]
    ref_cdf /= ref_cdf[-1]
    mapping = np.zeros(256, dtype=np.uint8)
    j = 0
    for i in range(256):
        while j < 255 and ref_cdf[j] < src_cdf[i]:
            j += 1
        mapping[i] = j
    return mapping[source]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train patch GAN and generate AI-forged medical images"
    )
    parser.add_argument("--real_dir",       type=str, default="dataset/real",
                        help="Directory of real preprocessed images")
    parser.add_argument("--output_dir",     type=str, default="dataset",
                        help="Dataset root directory")
    parser.add_argument("--gan_epochs",     type=int, default=100,
                        help="GAN training epochs (50-150 recommended)")
    parser.add_argument("--batch_size",     type=int, default=64,
                        help="Batch size for GAN training")
    parser.add_argument("--latent_dim",     type=int, default=100,
                        help="GAN latent space dimension")
    parser.add_argument("--num_forgeries",  type=int, default=1000,
                        help="Number of AI-forged images to generate")
    parser.add_argument("--gan_weights",    type=str, default=None,
                        help="Path to pre-trained generator (skip GAN training)")
    parser.add_argument("--seed",           type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    gan_dir    = output_dir / "gan_outputs"
    gan_dir.mkdir(parents=True, exist_ok=True)

    print(f"[gan_forgery] Device: {device}")

    # ---- Step 1: Train GAN (or load pre-trained) ----
    G = Generator(latent_dim=args.latent_dim).to(device)

    if args.gan_weights and Path(args.gan_weights).exists():
        print(f"[gan_forgery] Loading pre-trained generator: {args.gan_weights}")
        G.load_state_dict(torch.load(args.gan_weights, map_location=device))
        G.eval()
    else:
        print("[gan_forgery] Training patch GAN from scratch...")
        G = train_gan(
            real_dir   = args.real_dir,
            epochs     = args.gan_epochs,
            batch_size = args.batch_size,
            latent_dim = args.latent_dim,
            device     = device,
            out_dir    = gan_dir
        )

    # ---- Step 2: Generate AI forgeries ----
    generate_ai_forgeries(
        generator      = G,
        real_dir       = args.real_dir,
        output_dir     = output_dir,
        num_forgeries  = args.num_forgeries,
        device         = device,
        seed           = args.seed
    )

    print("\n" + "="*60)
    print("AI FORGERY GENERATION COMPLETE")
    print("="*60)
    print(f"\nYour dataset now has THREE forgery types:")
    print(f"  dataset/fake/      → copy-move + splicing (traditional)")
    print(f"  dataset/fake_ai/   → GAN-generated patches (AI-generated)")
    print(f"  dataset/masks/     → masks for traditional forgeries")
    print(f"  dataset/masks_ai/  → masks for AI forgeries")
    print(f"\nNext step: update dataset.py to include AI forgeries,")
    print(f"then run: python pretrain.py")


if __name__ == "__main__":
    main()
